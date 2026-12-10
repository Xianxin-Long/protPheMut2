"""Scores intra- and cross-chain direct couplings using weighted plmDCA.

E02 and E03 share a fit on an independently searched A alignment. E04 uses a
separately fitted, verified A|B alignment. Inputs use MSAEncoder codes. Unknown
residues are treated as gaps for deduplication and the 21-state Potts fit.
"""

from dataclasses import dataclass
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
    plmc_path: str | Path | None = None
    min_neff_per_column: float | None = None
    min_half_overlap: float | None = None
    split_seed: int = 0
    identity_threshold: float = 0.8
    min_column_coverage: float = 0.8
    min_distinct_amino_acids: int = 2
    top_k: int = 3


@dataclass
class DCAResult:
    """Feature scores and their mapping to the original alignment.

    Attributes:
        reference_positions: Chain-local reference positions for the original
            alignment columns, or an empty array for an invalid map.
        scores: Coupling scores keyed by zero-based chain A column index.
            Unscored target sites have NaN values in the final result.
        substitution_scores: Optional matrix of mutant-minus-wild-type log
            probabilities with one row per chain A column and one column per
            standard amino acid. Unscored rows contain NaN.
    """
    reference_positions: np.ndarray
    scores: dict[int, float]
    substitution_scores: np.ndarray | None = None


_PLMC_ALPHABET = b"-ACDEFGHIKLMNPQRSTVWY"


def _read_model_scores(model_path, length, weights, wt_query=None):
    """Read pair norms and optional WT-background substitution scores from plmc v2.

    The fit uses no focus sequence. The supplied wild-type query therefore
    defines the background for substitution scoring.

    Args:
        model_path: Path to the plmc v2 binary parameter file.
        length: Number of alignment columns used in the fit.
        weights: Per-sequence fitting weights used to verify the stored
            neighbor counts.
        wt_query: Optional standard amino acid codes (A=0 through Y=19) for
            the wild type at the retained columns.

    Returns:
        A square matrix of pair norms and an optional substitution-score
        matrix with one row per retained site and columns in MSA amino acid
        order. Returns None if the file, fitted parameters, or query is invalid.
    """
    q = len(_PLMC_ALPHABET)
    triangle_bytes = length * (length - 1) // 2 * q * q * 4
    expected_size = 40 + q + 4 * len(weights) + length * (5 + 8 * q) + 2 * triangle_bytes
    if not model_path.is_file() or model_path.stat().st_size != expected_size:
        return None

    with model_path.open("rb") as model:
        dimensions = np.fromfile(model, np.int32, count=4)
        if not np.array_equal(dimensions, [length, q, len(weights), 0]):
            return None
        model.seek(40)
        if model.read(q) != _PLMC_ALPHABET:
            return None
        # Some Windows plmc builds misread supplied weights. Check the actual
        # stored neighbor counts before accepting a nominally converged fit.
        neighbors = np.fromfile(model, np.float32, count=len(weights))
        if not np.allclose(neighbors, 1.0 / weights, rtol=1e-5):
            return None

        substitution_scores = None
        if wt_query is not None:
            wt_query = np.asarray(wt_query)
            if (wt_query.shape != (length,) or not np.issubdtype(wt_query.dtype, np.integer)
                    or np.any(wt_query < 0) or np.any(wt_query >= q - 1)):
                return None
            # The file alphabet starts with a gap, followed by the MSA amino acids.
            wt_states = wt_query.astype(np.intp) + 1
            # Skip target letters, their int32 offsets and single-site frequencies.
            model.seek(length * (5 + 4 * q), os.SEEK_CUR)
            fields = np.fromfile(model, np.float32, count=length * q).reshape(length, q)
            if not np.isfinite(fields).all():
                return None
            substitution_scores = fields.astype(np.float64)[:, 1:]
            substitution_scores -= fields[np.arange(length), wt_states, None]

        model.seek(-triangle_bytes, os.SEEK_END)
        pair_norms = np.zeros((length, length), dtype=np.float64)
        for i in range(length - 1):
            # Blocks are stored in (j, a_i, a_j) order for this i.
            n_right = length - i - 1
            blocks = np.fromfile(model, np.float32, count=n_right * q * q)
            blocks = blocks.reshape(-1, q, q).astype(np.float64)
            if not np.isfinite(blocks).all():
                return None
            if substitution_scores is not None:
                # Each raw J contributes once to mutations at either endpoint.
                j = np.arange(n_right)
                right_wt = wt_states[i + 1:]
                pair_wt = blocks[j, wt_states[i], right_wt][:, None]
                substitution_scores[i] += (blocks[j, 1:, right_wt] - pair_wt).sum(axis=0)
                substitution_scores[i + 1:] += blocks[:, wt_states[i], 1:] - pair_wt

            blocks -= blocks.mean(axis=1, keepdims=True)
            blocks -= blocks.mean(axis=2, keepdims=True)
            norms = np.linalg.norm(blocks, axis=(1, 2))
            pair_norms[i, i + 1:] = pair_norms[i + 1:, i] = norms
    return pair_norms, substitution_scores


def _fit_plmc(
    encoded_msa: np.ndarray,
    weights: np.ndarray,
    *,
    plmc_path: str | Path | None,
    lambda_h: float,
    lambda_j: float,
    max_iterations: int,
    num_threads: int,
    wt_query: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Fit a weighted 21-state Potts model and score the requested features.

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
        wt_query: WT codes for the retained columns, or None to compute only pair norms.

    Returns:
        Pair norms and (when requested) an L by
        20 matrix of mutant-minus-WT log probabilities. Failure returns None.
    """
    length = encoded_msa.shape[1]
    alphabet = _PLMC_ALPHABET
    letters = np.frombuffer(alphabet[1:] + alphabet[:1], dtype="S1")

    if plmc_path is None:
        name = "plmc.exe" if os.name == "nt" else "plmc"
        bundled = Path(__file__).resolve().parents[2] / "tools" / "plmc" / "bin" / name
        plmc_path = bundled if bundled.is_file() else name

    with TemporaryDirectory() as directory:
        inputs_dir = Path(directory)
        msa_path = inputs_dir / "alignment.fasta"
        weights_path = inputs_dir / "weights.txt"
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
            "-n", str(num_threads), "-m", str(max_iterations), str(msa_path),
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

        return _read_model_scores(model_path, length, weights, wt_query)


def reference_map(query, length_a, reference_positions):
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
        for chain_positions in (positions[:length_a], positions[length_a:]):
            mapped = chain_positions[chain_positions > 0]
            if len(np.unique(mapped)) != len(mapped):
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
) -> np.ndarray:
    """Select columns with a standard query residue and enough coverage and diversity.

    Args:
        rows: Encoded alignment rows included in the fit. Standard amino acids
            have codes 0 through 19.
        query: Reference row from the complete alignment.
        weights: Sequence weights aligned with rows. Only positive weights
            contribute to the count of distinct residues.
        settings: Minimum coverage and residue diversity required for each column.

    Returns:
        Original zero-based indices of retained columns.
    """
    valid = rows < 20
    coverage = np.average(valid, axis=0, weights=weights)
    eligible = (query < 20) & (coverage >= settings.min_column_coverage)
    positive = weights > 0
    for col in np.flatnonzero(eligible):
        residues = rows[positive & valid[:, col], col]
        eligible[col] = np.unique(residues).size >= settings.min_distinct_amino_acids
    return np.flatnonzero(eligible)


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


def _score_model(msa, row_indices, length_a, settings, result, *, num_thread, score_substitutions=False):
    """Fit one alignment subset and store the resulting feature scores.

    Args:
        msa: Integer-encoded alignment with the wild type in row zero.
        row_indices: Original row indices to include in this fit.
        length_a: Number of leading alignment columns belonging to chain A.
        settings: Fit, filtering, and partner selection settings.
        result: Output object updated with scores indexed by original columns.
        num_thread: Number of OpenMP threads allocated to plmc.
        score_substitutions: Whether to calculate substitution scores for an
            independent chain A alignment.

    Returns:
        A mapping from scored chain A columns to their sets of top partner
        columns for the split-half check. Empty if the check is disabled or
        no partner scores are available.
    """
    if not len(row_indices):
        return {}
    rows = msa[row_indices]
    weights = calculate_sequence_weights(rows, settings.identity_threshold)
    columns = _select_dca_columns(rows, msa[0], weights, settings)
    a_sites = np.flatnonzero(columns < length_a)
    cross_chain = length_a < msa.shape[1]
    candidates = np.flatnonzero(columns >= length_a) if cross_chain else a_sites
    enough_partners = len(candidates) >= settings.top_k + (0 if cross_chain else 1)
    if not a_sites.size or (not enough_partners and not score_substitutions):
        return {}
    if settings.min_neff_per_column is not None and weights.sum() / len(columns) < settings.min_neff_per_column:
        return {}

    fit_rows = rows[:, columns]
    wt_query = msa[0, columns] if score_substitutions else None

    fit = _fit_plmc(
        fit_rows, weights, plmc_path=settings.plmc_path,
        lambda_h=settings.lambda_h, lambda_j=settings.lambda_j,
        max_iterations=settings.max_iterations, num_threads=num_thread, wt_query=wt_query,
    )
    if fit is None:
        return {}
    norms, substitutions = fit
    if substitutions is not None:
        result.substitution_scores = np.full((length_a, 20), np.nan)
        result.substitution_scores[columns] = substitutions
    if not enough_partners:
        return {}
    corrected = _apply_dca_apc(norms)
    if corrected is None:
        return {}

    ranked_partners = {}
    for i in a_sites:
        partners = candidates[candidates != i]
        order = np.argsort(-corrected[i, partners], kind="stable")[:settings.top_k]
        chosen = partners[order]
        site = int(columns[i])
        result.scores[site] = float(corrected[i, chosen].mean())
        if settings.min_half_overlap is not None:
            ranked_partners[site] = set(columns[chosen])
    return ranked_partners


def _calculate_chain_dca(encoded_msa, length_a, verified_pairs, reference_positions, settings, num_thread):
    """Fit the full alignment and apply the configured depth and split-half checks.

    Args:
        encoded_msa: Encoded alignment with the reference query first.
        length_a: Number of leading chain A columns. A following chain B
            selects a cross-chain fit.
        verified_pairs: Boolean row mask marking verified pairs for a
            cross-chain fit. Unused for independent chain A input.
        reference_positions: Optional chain-local reference position per column.
        settings: Fit parameters and quality thresholds.
        num_thread: Number of OpenMP threads for each plmc fit.

    Returns:
        Scores mapped to the original chain A columns, including substitution
        scores when available for an independent chain A fit. Unavailable
        coupling scores are NaN.
    """
    msa = np.asarray(encoded_msa)
    n_rows, length = msa.shape
    query = msa[0] if n_rows else np.full(length, 20)
    positions = reference_map(query, length_a, reference_positions)
    result = DCAResult(positions, dict.fromkeys(range(length_a), np.nan))
    if not n_rows or not positions.size:
        return result
    msa = np.minimum(msa, 20).astype(np.uint8, copy=False)
    valid_rows = (msa[:, :length_a] < 20).any(axis=1)
    cross_chain = length_a < length
    if cross_chain:
        verified = np.asarray(verified_pairs)
        if verified.shape != (n_rows,) or verified.dtype != bool:
            return result
        valid_rows &= verified & (msa[:, length_a:] < 20).any(axis=1)
    if not valid_rows[0]:
        return result

    # Preserve query row zero and the original order after deduplication.
    indices = np.flatnonzero(valid_rows)
    _, first = np.unique(msa[indices], axis=0, return_index=True)
    indices = indices[np.sort(first)]
    ranked = _score_model(
        msa, indices, length_a, settings, result, score_substitutions=not cross_chain, num_thread=num_thread,
    )
    if ranked:
        shuffled = np.random.default_rng(settings.split_seed).permutation(indices)
        halves = [np.sort(half) for half in np.array_split(shuffled, 2)]
        left, right = (_score_model(msa, half, length_a, settings, DCAResult(positions, {}), num_thread=num_thread)
                       for half in halves)
        for site in ranked:
            if site in left and site in right:
                overlap = len(left[site] & right[site]) / settings.top_k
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
    num_thread: int = 1,
) -> DCAResult:
    """Calculate E02 substitution log ratios and E03 from one independent A fit.

    Args:
        encoded_msa: Two-dimensional integer-encoded A alignment, query first.
        chain_length_a: Number of chain A columns. Defaults to the input width.
        reference_positions: Chain-local reference position for each column.
            Supply one-based full-reference positions for a cropped or
            discontinuous construct. None numbers the ungapped query.
        settings: Fit and quality settings. Depth and stability checks run only
            when their thresholds are set.
        num_thread: Number of OpenMP threads for each plmc fit.

    Returns:
        A DCAResult with substitution-specific E02 values and the E03
        top-partner summary for each site. An invalid reference map leaves
        both features unscored.

    Raises:
        ValueError: If the specified chain A length differs from the input width.
    """
    length = encoded_msa.shape[1]
    if chain_length_a is not None and chain_length_a != length:
        raise ValueError("Intra-chain DCA requires an independent A alignment")
    return _calculate_chain_dca(encoded_msa, length, None, reference_positions, settings, num_thread)


def calculate_cross_chain_dca(
    encoded_msa: np.ndarray,
    chain_length_a: int,
    *,
    verified_pairs: np.ndarray | None = None,
    reference_positions: np.ndarray | None = None,
    settings: DCASettings = DCASettings(),
    num_thread: int = 1,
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
        num_thread: Number of OpenMP threads for each plmc fit.

    Returns:
        A DCAResult with A-site scores from B partners. APC uses all retained
        columns before B partners are selected. An invalid reference map, an
        unusable pairing mask, or an unverified query yields NaN scores.

    Raises:
        ValueError: If either chain has no columns at the specified boundary.
    """
    if not 0 < chain_length_a < encoded_msa.shape[1]:
        raise ValueError("A paired alignment must contain columns for both A and B")
    return _calculate_chain_dca(
        encoded_msa, chain_length_a, verified_pairs, reference_positions, settings, num_thread,
    )
