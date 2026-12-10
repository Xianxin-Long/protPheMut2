"""Select diverse E01 cluster representatives from a WT-aligned protein MSA."""

from collections.abc import Sequence

import numba
import numpy as np


@numba.njit
def _update_nearest_distances(msa, rows, selected, columns, nearest):
    """Update minimum distances in place after selecting an alignment row.

    Args:
        msa: Integer-encoded alignment containing the candidate rows.
        rows: Alignment row indices in candidate order.
        selected: Encoded sequence of the newly selected representative.
        columns: Wild-type-aligned columns with standard residues in selected.
        nearest: Minimum distance to any selected row for each candidate.
            Entries with values at or below zero are skipped.
    """
    for i, row in enumerate(rows):
        if nearest[i] <= 0:
            continue
        compared = 0
        mismatches = 0
        for col in columns:
            residue = msa[row, col]
            if residue < 20:
                compared += 1
                mismatches += residue != selected[col]
        # No shared residues provide no evidence of divergence.
        distance = mismatches / max(1, compared)
        nearest[i] = min(nearest[i], distance)


def select_diverse_rows(
    encoded_msa: np.ndarray,
    representative_rows: Sequence[int] | np.ndarray,
    *,
    max_sequences: int = 150,
    seed: int = 42,
) -> np.ndarray:
    """Select representatives by maximizing distance to the nearest selected row.

    Distance is the fraction of mismatches at wild-type-aligned sites where
    both rows contain standard amino acids. Ties are resolved by seeded sampling.

    Args:
        encoded_msa: Integer-encoded alignment with the wild type in row zero.
        representative_rows: One row index per cluster, including the wild
            type, in stable sequence-ID order.
        max_sequences: Maximum number of rows to select, including the wild type.
        seed: Random seed for breaking distance ties.

    Returns:
        An array of row indices starting with zero. If all representatives fit,
        the remaining rows retain their input order.
    """
    rows = np.asarray(representative_rows, dtype=np.intp)
    candidates = rows[rows != 0]
    if len(candidates) < max_sequences:
        return np.r_[0, candidates]

    rng = np.random.default_rng(seed)
    wt_sites = encoded_msa[0] != 20  # A query gap has no WT position.
    selected = [0]
    nearest = np.ones(len(candidates))
    while len(selected) < max_sequences:
        last = encoded_msa[selected[-1]]
        columns = np.flatnonzero(wt_sites & (last < 20))
        _update_nearest_distances(encoded_msa, candidates, last, columns, nearest)
        tied = np.flatnonzero(nearest == nearest.max())
        winner = rng.choice(tied)
        selected.append(candidates[winner])
        nearest[winner] = -1.0
    return np.asarray(selected, dtype=np.intp)
