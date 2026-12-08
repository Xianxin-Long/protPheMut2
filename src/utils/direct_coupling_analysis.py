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
    """Settings for the plmc fit and its quality checks.

    The regularization defaults follow the plmc test presets.

    Attributes:
        lambda_h: Positive regularization coefficient for single-site fields.
        lambda_j: Positive regularization coefficient for pairwise couplings.
        max_iterations: Maximum number of optimizer iterations. Zero lets plmc
            run without an iteration cap.
        num_threads: Number of OpenMP threads used by plmc, a positive integer.
        plmc_path: Path to the executable. When omitted, use the bundled binary
            if present, then look for plmc on PATH.
        min_neff_per_column: Minimum effective sequence count per retained column.
            None disables the depth check.
        min_half_overlap: Minimum fraction of shared top-ranked partners in two
            disjoint half-samples. A missing score in either half fails the check
            for that site. None disables the check.
        split_seed: Random seed used to split the alignment into halves.
        identity_threshold: Minimum pairwise identity used for sequence weighting.
        min_column_coverage: Minimum weighted fraction of standard residues in a column.
        min_distinct_amino_acids: Minimum number of observed amino acids in a column.
        top_k: Number of highest-scoring partners averaged for each target site.
    """

    lambda_h: float = 0.01
    lambda_j: float = 16.0
    max_iterations: int = 0
    num_threads: int = 1
    plmc_path: str | Path | None = None
    min_neff_per_column: float | None = None
    min_half_overlap: float | None = None
    split_seed: int = 0
    identity_threshold: float = 0.8
    min_column_coverage: float = 0.8
    min_distinct_amino_acids: int = 2
    top_k: int = 3


@dataclass(frozen=True)
class DCAPartner:
    """Coordinates and scores for one of a site's strongest partners.

    Partners belong to chain A for an intra-chain fit and chain B for a
    cross-chain fit.

    Attributes:
        column: Zero-based column within the partner chain before filtering.
        reference_position: One-based position in the partner chain's reference.
        raw_score: Frobenius norm of the coupling block in the zero-sum gauge.
        corrected_score: Signed score after average product correction (APC).
    """

    column: int  # Zero-based column within the partner chain, before filtering.
    reference_position: int  # One-based position in the supplied reference map.
    raw_score: float
    corrected_score: float


@dataclass
class DCAResult:
    """Site scores, partner coordinates, and fit statistics for a DCA model.

    Attributes:
        scope: Alignment used for fitting, either A or the concatenated A|B.
        settings: Fit parameters and quality thresholds.
        reference_positions: Chain-local reference positions for the original
            alignment columns. An invalid explicit map produces an empty array.
            Cropped or discontinuous constructs require a full-reference map.
        chain_length_a: Number of chain A columns before filtering.
        n_input: Number of sequences before row filtering and deduplication.
        scores: Mean of the top-k APC-corrected partner scores at
            each original zero-based A column. Unavailable scores and scores
            that fail quality checks are NaN.
        partners: Selected partners per site with a score from the full fit,
            in descending order of corrected score.
        row_indices: Original row indices of the deduplicated sequences fitted.
        weights: Sequence weights in row_indices order.
        columns: Zero-based original column indices retained for fitting.
        coverage: Weighted fraction of standard amino acids at each original
            alignment column.
        iterations: Last reported iteration of a successful fit, if available.
        half_overlap: Fraction of top-ranked partners shared by the two half-sample
            fits at each assessed site. An unavailable comparison gives NaN.
    """

    scope: str
    settings: DCASettings
    reference_positions: np.ndarray
    chain_length_a: int
    n_input: int
    scores: dict[int, float]
    partners: dict[int, tuple[DCAPartner, ...]] = field(default_factory=dict)
    row_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    weights: np.ndarray = field(default_factory=lambda: np.empty(0))
    columns: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    coverage: np.ndarray = field(default_factory=lambda: np.empty(0))
    iterations: int | None = None
    half_overlap: dict[int, float] = field(default_factory=dict)

    @property
    def n_eff(self) -> float:
        """Effective sequence count, the sum of the deduplicated row weights."""
        return float(self.weights.sum())

    @property
    def neff_per_column(self) -> float:
        """Effective sequence count per retained column, or NaN for zero columns."""
        return self.n_eff / len(self.columns) if self.columns.size else np.nan


def _read_pair_norms(model_path, length, weights, q):
    """Read zero-sum pairwise coupling norms from a float32 plmc v2 model.

    Args:
        model_path: Path to the binary model written by plmc.
        length: Number of fitted alignment columns.
        weights: Fitting weights in row order. Their reciprocals must match the
            neighbor counts stored in the model.
        q: Number of alphabet states, including the gap.

    Returns:
        A symmetric matrix of Frobenius norms, or None if the file is missing,
        its size is incorrect, or the stored weights disagree.
    """
    # Header and alphabet, row weights, query and site map, fields, then
    # two upper triangles of float32 blocks (pair frequencies followed by J).
    triangle_bytes = length * (length - 1) // 2 * q * q * 4
    expected_size = 40 + q + 4 * len(weights) + length * (5 + 8 * q) + 2 * triangle_bytes
    if not model_path.is_file() or model_path.stat().st_size != expected_size:
        return None

    with model_path.open("rb") as model:
        # Some Windows plmc builds misread supplied weights. Check the actual
        # stored neighbor counts before accepting a nominally converged fit.
        model.seek(40 + q)
        neighbors = np.fromfile(model, np.float32, count=len(weights))
        if not np.allclose(neighbors, 1.0 / weights, rtol=1e-5):
            return None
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
    return scores


def _fit_plmc(
    encoded_msa: np.ndarray,
    weights: np.ndarray,
    *,
    plmc_path: str | Path | None,
    lambda_h: float,
    lambda_j: float,
    max_iterations: int,
    num_threads: int,
) -> tuple[np.ndarray, int | None] | None:
    """Fit a weighted 21-state Potts model and read its zero-sum coupling norms.

    Args:
        encoded_msa: Two-dimensional array of retained alignment columns in
            model order. Codes 0 through 19 follow ACDEFGHIKLMNPQRSTVWY, and
            code 20 denotes a gap.
        weights: One fitting weight per sequence in alignment order.
        plmc_path: Executable path. When omitted, try the bundled binary, then PATH.
        lambda_h: Regularization coefficient for single-site fields.
        lambda_j: Regularization coefficient for pairwise couplings.
        max_iterations: Maximum number of optimizer iterations, or zero for no cap.
        num_threads: Number of OpenMP threads allocated to plmc.

    Returns:
        A pair containing the symmetric coupling norm matrix and the last
        reported iteration, if available. A launch, fit, or model validation
        failure returns None.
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
        except OSError:
            return None

        # plmc can exit with 0 after an L-BFGS failure. Use its last optimizer status.
        lines = process.stdout.splitlines()
        status = next(
            (line.partition(":")[2].strip() for line in reversed(lines)
             if line.startswith("Gradient optimization: ")), None,
        )
        if process.returncode != 0 or status != "Minimization success":
            return None

        raw = _read_pair_norms(model_path, length, weights, len(alphabet))
        if raw is None:
            return None
        steps = (line.partition("\t")[0] for line in reversed(lines))
        return raw, next((int(step) for step in steps if step.isdecimal()), None)


def _reference_map(query, length_a, reference_positions):
    """Map alignment columns to reference positions within each chain.

    Args:
        query: Integer-encoded reference row. Code 20 marks a gap. Unknown
            residues each occupy one reference position.
        length_a: Number of leading chain A columns. Numbering restarts on B.
        reference_positions: Explicit integer position for each input column,
            or None to derive positions from the query.

    Returns:
        A position array matching the query shape. Derived positions are
        one-based with zero for gaps. An explicit map with the wrong shape or
        type, or a nonpositive position for a standard residue, yields an empty
        array.
    """
    if reference_positions is not None:
        positions = np.asarray(reference_positions)
        if (positions.shape != query.shape or not np.issubdtype(positions.dtype, np.integer)
                or np.any(positions[query < 20] < 1)):
            return np.empty(0, dtype=int)
        return positions.copy()
    # An unknown query residue consumes a reference position; an alignment gap does not.
    residues = query != 20
    positions = np.concatenate((residues[:length_a].cumsum(), residues[length_a:].cumsum()))
    positions[~residues] = 0
    return positions


def _select_dca_columns(
    rows: np.ndarray, query: np.ndarray, weights: np.ndarray,
    settings: DCASettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Select columns with a standard query residue and enough coverage and diversity.

    Args:
        rows: Encoded alignment rows included in the fit. Standard amino acids
            have codes 0 through 19.
        query: Reference row from the complete alignment.
        weights: Sequence weights aligned with rows. Only positive weights
            contribute to the count of distinct residues.
        settings: Minimum coverage and residue diversity required for each column.

    Returns:
        Original zero-based indices of retained columns and the weighted
        coverage of every input column.
    """
    valid = rows < 20
    coverage = np.average(valid, axis=0, weights=weights)
    eligible = (query < 20) & (coverage >= settings.min_column_coverage)
    positive = weights > 0
    for col in np.flatnonzero(eligible):
        residues = rows[positive & valid[:, col], col]
        eligible[col] = np.unique(residues).size >= settings.min_distinct_amino_acids
    return np.flatnonzero(eligible), coverage


def _apply_dca_apc(raw: np.ndarray) -> np.ndarray | None:
    """Apply average product correction using off-diagonal row and overall means.

    Args:
        raw: Symmetric matrix of Frobenius norms for the retained sites.

    Returns:
        The corrected matrix with a zero diagonal, or None when the overall
        mean is nonfinite or at most 1e-12.
    """
    corrected = np.array(raw, dtype=np.float64, copy=True)
    np.fill_diagonal(corrected, 0.0)
    row_means = corrected.sum(axis=1) / (len(corrected) - 1)
    overall = row_means.mean()
    if not np.isfinite(overall) or overall <= 1e-12:
        return None
    corrected -= np.outer(row_means, row_means) / overall
    np.fill_diagonal(corrected, 0.0)
    return corrected


def _record_top_partners(raw, corrected, a_sites, candidates, offset, result):
    """Store the top partners by signed APC score and their mean per site.

    Args:
        raw: Matrix of Frobenius norms between retained columns.
        corrected: Matrix of APC-corrected scores aligned with raw.
        a_sites: Indices of chain A sites in the retained-column matrix.
        candidates: Indices of potential partners in the same matrix. Each
            site's own index is excluded.
        offset: Start column of the partner chain in the original alignment.
            Subtract this to obtain a chain-local column index.
        result: Result object whose partner records and site scores are updated.
    """
    columns = result.columns
    for i in a_sites:
        partners = candidates[candidates != i]
        order = np.argsort(-corrected[i, partners], kind="stable")[:result.settings.top_k]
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


def _score_model(msa, row_indices, result):
    """Fit the selected rows using the full alignment's reference coordinates.

    Args:
        msa: Complete encoded alignment with the reference in its first row.
        row_indices: Original row indices in msa used for this fit.
        result: Object updated with filter results, partners, and site scores.
    """
    settings = result.settings
    result.row_indices = row_indices
    rows = msa[row_indices]
    result.weights = calculate_sequence_weights(rows, settings.identity_threshold)
    result.columns, result.coverage = _select_dca_columns(rows, msa[0], result.weights, settings)

    columns = result.columns
    length_a = result.chain_length_a
    a_sites = np.flatnonzero(columns < length_a)
    cross_chain = result.scope == "A|B"
    partners = np.flatnonzero(columns >= length_a) if cross_chain else a_sites
    required_sites = settings.top_k if cross_chain else settings.top_k + 1
    if not a_sites.size or len(partners) < required_sites:
        return
    min_depth = settings.min_neff_per_column
    if min_depth is not None and result.neff_per_column < min_depth:
        return

    fit = _fit_plmc(
        rows[:, columns], result.weights, plmc_path=settings.plmc_path,
        lambda_h=settings.lambda_h, lambda_j=settings.lambda_j,
        max_iterations=settings.max_iterations, num_threads=settings.num_threads,
    )
    if fit is None:
        return
    raw, result.iterations = fit
    corrected = _apply_dca_apc(raw)
    if corrected is not None:
        _record_top_partners(raw, corrected, a_sites, partners, length_a if cross_chain else 0, result)


def _calculate_chain_dca(encoded_msa, length_a, scope, verified_pairs, reference_positions, settings):
    """Filter and deduplicate rows, then score intra- or cross-chain couplings.

    Args:
        encoded_msa: Integer-encoded alignment with the query first and chain A
            in the leading columns.
        length_a: Number of leading chain A columns in the original alignment.
        scope: A for an intra-chain fit or A|B for a verified paired fit.
        verified_pairs: Boolean mask in input row order for the paired fit.
            Without row-wise verification, all cross-chain scores are NaN.
        reference_positions: Chain-local reference positions in input column
            order, or None to derive them from the query.
        settings: plmc parameters, depth threshold, and split-half check settings.

    Returns:
        A DCAResult with scores, partners, and quality statistics for the
        original A columns. Scores are NaN when the coordinate map is invalid.
    """
    msa = np.asarray(encoded_msa)
    n_rows, length = msa.shape
    query = msa[0] if n_rows else np.full(length, 20)
    positions = _reference_map(query, length_a, reference_positions)

    def empty_result():
        """Initialize one result using the input alignment's reference coordinates.

        Returns:
            A DCAResult with a NaN score for each original chain A column.
        """
        return DCAResult(
            scope=scope, settings=settings, reference_positions=positions,
            chain_length_a=length_a, n_input=n_rows,
            scores=dict.fromkeys(range(length_a), np.nan),
        )

    result = empty_result()
    if not n_rows or not positions.size:
        return result
    msa = np.minimum(msa, 20).astype(np.uint8, copy=False)
    valid_rows = (msa[:, :length_a] < 20).any(axis=1)
    if scope == "A|B":
        verified = np.asarray(verified_pairs)
        if verified.shape != (n_rows,) or verified.dtype != bool:
            return result
        valid_rows &= verified & (msa[:, length_a:] < 20).any(axis=1)
    if not valid_rows[0]:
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
                overlap = len(left & right) / settings.top_k
            result.half_overlap[site] = overlap
            if overlap >= settings.min_half_overlap:
                continue
            result.scores[site] = np.nan
    return result


def calculate_intra_chain_dca(
    encoded_msa: np.ndarray,
    chain_length_a: int | None = None,
    *,
    reference_positions: np.ndarray | None = None,
    settings: DCASettings = DCASettings(),
) -> DCAResult:
    """Calculate intra-chain DCA feature E03 from an independent chain A alignment.

    Args:
        encoded_msa: Two-dimensional integer-encoded A alignment, query first.
        chain_length_a: Number of chain A columns. Defaults to the input width.
        reference_positions: Chain-local reference position for each column.
            Supply one-based full-reference positions for a cropped or
            discontinuous construct. None numbers the ungapped query.
        settings: Fit and quality settings. Depth and stability checks run only
            when their thresholds are set.

    Returns:
        A DCAResult with A-site scores and partners. Each dimensionless score
        is shared by substitutions at the same site. An invalid explicit
        reference map yields NaN scores.

    Raises:
        ValueError: If the specified chain A length differs from the input width.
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
    """Calculate cross-chain DCA feature E04 from a paired A|B alignment.

    Args:
        encoded_msa: Two-dimensional encoded alignment, with A before B and
            the construct-mapped query in row zero.
        chain_length_a: Number of leading A columns. The remaining columns
            belong to B.
        verified_pairs: Boolean row mask marking upstream verification of
            query mapping, homolog identity, species, and paralog resolution.
            Unverified rows and rows lacking standard residues on either chain
            are excluded before deduplication and weighting.
        reference_positions: Chain-local reference positions for A followed by
            B. None numbers each chain's ungapped query starting at one.
        settings: Fit parameters and depth and split-half stability thresholds.

    Returns:
        A DCAResult with A-site scores and B partners. APC uses all retained
        columns before B partners are selected. An invalid reference map, an
        unusable pairing mask, or an unverified query yields NaN scores.

    Raises:
        ValueError: If either chain has no columns at the specified boundary.
    """
    if not 0 < chain_length_a < encoded_msa.shape[1]:
        raise ValueError("A paired alignment must contain columns for both A and B")
    return _calculate_chain_dca(
        encoded_msa, chain_length_a, "A|B", verified_pairs, reference_positions, settings,
    )
