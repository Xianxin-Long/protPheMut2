"""Scores intra- and cross-chain direct couplings using weighted plmDCA.

E03 uses an independently searched A alignment. E04 uses a separately fitted,
verified A|B alignment. Inputs use the residue codes of MSAEncoder. Unknown
residues are treated as gaps for deduplication and the 21-state Potts fit.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from src.utils.entropy import calculate_sequence_weights


@dataclass(frozen=True)
class DCASettings:
    """Fit and QC settings. Regularization defaults are plmc test presets.

    Use positive regularization, iteration and thread counts. The research
    plan leaves the depth and stability cutoffs to label-free QC.
    If a cutoff is None, its check is unassessed. Setting min_half_overlap
    enables two disjoint fits and requires that fraction of shared top-3
    partners at each A site (0, 1/3, 2/3 or 1). A half with no score fails.
    """

    lambda_h: float = 0.01
    lambda_j: float = 16.0
    max_iterations: int = 200
    num_threads: int = 1
    plmc_path: str | Path | None = None
    min_neff_per_column: float | None = None
    min_half_overlap: float | None = None
    split_seed: int = 0


@dataclass(frozen=True)
class DCAPartner:
    """A top-3 partner on A (intra) or B (cross), with its F and signed C."""

    column: int  # Zero-based column within the partner chain, before filtering.
    reference_position: int  # One-based position in the supplied reference map.
    raw_score: float
    corrected_score: float


@dataclass
class DCAResult:
    """Scores keyed by original zero-based A column, with NA reasons and QC.

    reference_positions covers all input columns, using chain-local reference
    coordinates. columns indexes those retained for fitting; row_indices and
    weights describe the actual, deduplicated fit input. coverage is weighted
    amino-acid coverage per original column (1 - coverage is the gap fraction).
    For a cropped/discontinuous construct supply its full reference mapping.
    """

    scope: str
    settings: DCASettings
    reference_positions: np.ndarray
    chain_length_a: int
    n_input: int
    scores: dict[int, float]
    missing_reasons: dict[int, str]
    partners: dict[int, tuple[DCAPartner, ...]] = field(default_factory=dict)
    row_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    weights: np.ndarray = field(default_factory=lambda: np.empty(0))
    columns: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    coverage: np.ndarray = field(default_factory=lambda: np.empty(0))
    fit_status: str = "not fitted"
    half_overlap: dict[int, float] = field(default_factory=dict)

    @property
    def n_eff(self) -> float:
        return float(self.weights.sum())

    @property
    def neff_per_column(self) -> float:
        return self.n_eff / len(self.columns) if self.columns.size else np.nan


def _read_pair_norms(model_path, length, weights, q, fit_status):
    """Read float32 plmc v2 parameters and center each 21-state pair block."""
    # Header and alphabet, row weights, query and site map, fields, then
    # two upper triangles of float32 blocks (pair frequencies followed by J).
    triangle_bytes = length * (length - 1) // 2 * q * q * 4
    expected_size = 40 + q + 4 * len(weights) + length * (5 + 8 * q) + 2 * triangle_bytes
    if not model_path.is_file() or model_path.stat().st_size != expected_size:
        return None, "plmc_invalid_model_size"

    with model_path.open("rb") as model:
        # Some Windows plmc builds misread supplied weights. Check the actual
        # stored neighbor counts before accepting a nominally converged fit.
        model.seek(40 + q)
        neighbors = np.fromfile(model, np.float32, count=len(weights))
        if not np.allclose(neighbors, 1.0 / weights, rtol=1e-5):
            return None, "plmc_weight_mismatch"
        model.seek(-triangle_bytes, os.SEEK_END)
        scores = np.zeros((length, length), dtype=np.float64)
        for i in range(length - 1):
            count = (length - i - 1) * q * q
            blocks = np.fromfile(model, np.float32, count=count)
            # Blocks are stored in (j, a_i, a_j) order for this i.
            blocks = blocks.reshape(-1, q, q).astype(np.float64)
            blocks -= blocks.mean(axis=1, keepdims=True)
            blocks -= blocks.mean(axis=2, keepdims=True)
            norms = np.linalg.norm(blocks, axis=(1, 2))
            scores[i, i + 1:] = scores[i + 1:, i] = norms
    return scores, fit_status


def _fit_plmc(
    encoded_msa: np.ndarray,
    weights: np.ndarray,
    *,
    plmc_path: str | Path | None,
    lambda_h: float,
    lambda_j: float,
    max_iterations: int,
    num_threads: int,
) -> tuple[np.ndarray | None, str]:
    """Fits a weighted 21-state Potts model and reads its zero-sum pair norms.

    The input contains the retained columns in model order. Residues 0..19
    follow ACDEFGHIKLMNPQRSTVWY and code 20 denotes a gap. The status is the
    optimizer's convergence message on success, or the cause of failure.
    """
    length = encoded_msa.shape[1]
    alphabet = b"-ACDEFGHIKLMNPQRSTVWY"
    letters = np.frombuffer(alphabet[1:] + alphabet[:1], dtype="S1")

    if plmc_path is None:
        name = "plmc.exe" if os.name == "nt" else "plmc"
        bundled = Path(__file__).resolve().parents[2] / "tools" / "plmc" / "bin" / name
        plmc_path = bundled if bundled.is_file() else name

    with TemporaryDirectory() as directory:
        msa_path = Path(directory) / "alignment.fasta"
        weights_path = Path(directory) / "weights.txt"
        model_path = Path(directory) / "model.params"
        with msa_path.open("wb") as handle:
            for index, row in enumerate(encoded_msa):
                handle.write(f">seq{index}\n".encode("ascii"))
                handle.write(letters[row].tobytes() + b"\n")
        np.savetxt(weights_path, weights, fmt="%.17g")
        command = [
            str(plmc_path), "-a", alphabet.decode("ascii"),
            "-w", str(weights_path), "-o", str(model_path),
            "-lh", str(lambda_h), "-le", str(lambda_j), "-lg", "0",
            "-m", str(max_iterations), str(msa_path),
        ]
        try:
            process = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace",
                env={**os.environ, "OMP_NUM_THREADS": str(num_threads)},
            )
        except OSError as exc:
            return None, f"plmc_launch_error: {exc}"

        lines = process.stdout.splitlines()
        if process.returncode != 0:
            detail = lines[-1] if lines else ""
            return None, f"plmc_exit_{process.returncode}: {detail}"
        # plmc also exits with 0 and writes a model after an L-BFGS failure.
        prefix = "Gradient optimization: "
        status = next(
            (line[len(prefix):].strip() for line in reversed(lines)
             if line.startswith(prefix)), "missing_status",
        )
        iterations = next(
            (line.split("\t", 1)[0] for line in reversed(lines)
             if line.split("\t", 1)[0].isdigit()), None,
        )
        fit_status = f"{status} (iterations={iterations})" if iterations else status
        if status != "Minimization success":
            return None, f"plmc_not_converged: {fit_status}"

        return _read_pair_norms(model_path, length, weights, len(alphabet), fit_status)


def _reference_map(query, length_a, reference_positions):
    if reference_positions is not None:
        positions = np.asarray(reference_positions)
        if positions.shape != query.shape or not np.issubdtype(positions.dtype, np.integer):
            raise ValueError("reference_positions must contain one integer per input column")
        if np.any(positions[query < 20] < 1):
            raise ValueError("Standard query residues require positive reference positions")
        return positions.copy()
    # An unknown query residue consumes a reference position; an alignment gap does not.
    residues = query != 20
    positions = np.concatenate((residues[:length_a].cumsum(), residues[length_a:].cumsum()))
    positions[~residues] = 0
    return positions


def _select_dca_columns(
    rows: np.ndarray, query: np.ndarray, weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return variable query columns with >=80% weighted coverage, and all coverages."""
    valid = rows < 20
    coverage = np.average(valid, axis=0, weights=weights)
    eligible = (query < 20) & (coverage >= 0.8)
    positive = weights > 0
    for col in np.flatnonzero(eligible):
        residues = rows[positive & valid[:, col], col]
        eligible[col] = np.unique(residues).size >= 2
    return np.flatnonzero(eligible), coverage


def _apply_dca_apc(raw: np.ndarray) -> np.ndarray | None:
    """Correct the full Frobenius matrix using off-diagonal row and global means."""
    corrected = np.array(raw, dtype=np.float64, copy=True)
    np.fill_diagonal(corrected, 0.0)
    row_means = corrected.sum(axis=1) / (len(corrected) - 1)
    overall = row_means.mean()
    if not np.isfinite(overall) or overall <= 1e-12:
        return None
    corrected -= np.outer(row_means, row_means) / overall
    np.fill_diagonal(corrected, 0.0)
    return corrected


def _record_top3(raw, corrected, a_sites, candidates, offset, result):
    """Rank partners by signed APC score and retain their raw Frobenius norms."""
    columns = result.columns
    for i in a_sites:
        partners = candidates[candidates != i]
        order = np.argsort(-corrected[i, partners], kind="stable")[:3]
        chosen = partners[order]
        site = int(columns[i])
        result.partners[site] = tuple(
            DCAPartner(
                column=int(columns[j]) - offset,
                reference_position=int(result.reference_positions[columns[j]]),
                raw_score=float(raw[i, j]),
                corrected_score=float(corrected[i, j]),
            )
            for j in chosen
        )
        result.scores[site] = float(corrected[i, chosen].mean())
        del result.missing_reasons[site]


def _score_model(msa, row_indices, result):
    """Fit on the selected rows, keeping the same query coordinates for split fits."""
    settings = result.settings
    result.row_indices = row_indices
    rows = msa[row_indices]
    result.weights = calculate_sequence_weights(rows)
    result.columns, result.coverage = _select_dca_columns(rows, msa[0], result.weights)

    columns = result.columns
    length_a = result.chain_length_a
    a_sites = np.flatnonzero(columns < length_a)
    cross_chain = result.scope == "A|B"
    partners = np.flatnonzero(columns >= length_a) if cross_chain else a_sites
    if a_sites.size == 0:
        return
    if len(partners) < (3 if cross_chain else 4):
        reason = "fewer than three eligible partners"
    elif (
        settings.min_neff_per_column is not None
        and result.neff_per_column < settings.min_neff_per_column
    ):
        reason = "insufficient N_eff/L"
    else:
        raw, result.fit_status = _fit_plmc(
            rows[:, columns], result.weights, plmc_path=settings.plmc_path,
            lambda_h=settings.lambda_h, lambda_j=settings.lambda_j,
            max_iterations=settings.max_iterations, num_threads=settings.num_threads,
        )
        reason = result.fit_status
        if raw is not None:
            corrected = _apply_dca_apc(raw)
            if corrected is not None:
                offset = length_a if cross_chain else 0
                _record_top3(raw, corrected, a_sites, partners, offset, result)
                return
            reason = "near-zero or nonfinite APC denominator"

    for site in columns[a_sites]:
        result.missing_reasons[int(site)] = reason


def _calculate_chain_dca(encoded_msa, length_a, scope, verified_pairs, reference_positions, settings):
    msa = np.asarray(encoded_msa)
    n_rows, length = msa.shape
    query = msa[0] if n_rows else np.full(length, 20)
    positions = _reference_map(query, length_a, reference_positions)

    def empty_result():
        return DCAResult(
            scope=scope, settings=settings, reference_positions=positions,
            chain_length_a=length_a, n_input=n_rows,
            scores=dict.fromkeys(range(length_a), np.nan),
            missing_reasons=dict.fromkeys(range(length_a), "ineligible A column"),
        )

    result = empty_result()
    msa = np.minimum(msa, 20).astype(np.uint8, copy=False)
    valid_rows = (msa[:, :length_a] < 20).any(axis=1)
    if scope == "A|B":
        if verified_pairs is None:
            result.missing_reasons = dict.fromkeys(result.scores, "unverified pairing")
            return result
        verified = np.asarray(verified_pairs)
        if verified.shape != (n_rows,) or verified.dtype != bool:
            raise ValueError("verified_pairs must be a boolean mask in alignment row order")
        valid_rows &= verified & (msa[:, length_a:] < 20).any(axis=1)
    if not n_rows or not valid_rows[0]:
        result.missing_reasons = dict.fromkeys(result.scores, "missing or unverified query")
        return result

    # Keep the first representative and original ordering, including the query.
    indices = np.flatnonzero(valid_rows)
    _, first = np.unique(msa[indices], axis=0, return_index=True)
    indices = indices[np.sort(first)]
    _score_model(msa, indices, result)

    if settings.min_half_overlap is not None and result.partners:
        shuffled = np.random.default_rng(settings.split_seed).permutation(indices)
        halves = []
        for half in np.array_split(shuffled, 2):
            replicate = empty_result()
            _score_model(msa, np.sort(half), replicate)
            halves.append(replicate.partners)
        for site in result.partners:
            overlap = np.nan
            if all(site in half for half in halves):
                left, right = ({p.column for p in half[site]} for half in halves)
                overlap = len(left & right) / 3
            result.half_overlap[site] = overlap
            if overlap >= settings.min_half_overlap:
                continue
            result.scores[site] = np.nan
            result.missing_reasons[site] = "split-half top-3 stability failed"
    return result


def calculate_intra_chain_dca(
    encoded_msa: np.ndarray,
    chain_length_a: int | None = None,
    *,
    reference_positions: np.ndarray | None = None,
    settings: DCASettings = DCASettings(),
) -> DCAResult:
    """Fit E03 on the independently searched A MSA, reference sequence first.

    chain_length_a, if supplied, must equal the full width of the input.
    Pass one-based reference_positions when the input is a construct.
    Scores are dimensionless and shared by all substitutions at each site.
    With unset depth/stability cutoffs they are technical estimates.
    """
    length = encoded_msa.shape[1]
    if chain_length_a is not None and chain_length_a != length:
        raise ValueError("Intra-chain DCA requires an independent A alignment")
    return _calculate_chain_dca(encoded_msa, length, "A", None, reference_positions, settings)


def calculate_cross_chain_dca(
    encoded_msa: np.ndarray,
    chain_length_a: int,
    *,
    verified_pairs: np.ndarray | None = None,
    reference_positions: np.ndarray | None = None,
    settings: DCASettings = DCASettings(),
) -> DCAResult:
    """Fit E04 on a concatenated A|B MSA, with its mapped query in row zero.

    verified_pairs is the upstream, per-row verification of query/construct
    mapping and homolog identity, species and paralog resolution. Unverified
    and single-chain padding rows are excluded before deduplication/weighting.
    Without a verified query, scores are NA. reference_positions enumerates
    A followed by B using one-based positions in each full reference. If
    omitted, numbering starts at one on each chain's ungapped query.
    APC uses every retained A and B column before extracting partners on B.
    """
    if not 0 < chain_length_a < encoded_msa.shape[1]:
        raise ValueError("A paired alignment must contain columns for both A and B")
    return _calculate_chain_dca(
        encoded_msa, chain_length_a, "A|B", verified_pairs, reference_positions, settings,
    )
