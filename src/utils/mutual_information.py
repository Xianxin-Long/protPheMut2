"""Calculates weighted mutual information and intra- and cross-chain scores."""

import numpy as np

from src.utils import entropy

# Preserve the sequence-weight helper previously exposed by this module.
calculate_sequence_weights = entropy.calculate_sequence_weights


def select_mi_columns(
    encoded_msa: np.ndarray,
    weights: np.ndarray,
    min_coverage: float = 0.8,
) -> np.ndarray:
    """Selects variable alignment columns with sufficient weighted coverage.

    The first sequence is the reference. Columns must contain a standard amino
    acid in the reference and at least two distinct amino acids among sequences
    with positive weights.

    Args:
        encoded_msa: Nonempty integer array of shape (num_sequences,
            num_positions). Codes 0 through 19 represent standard amino acids;
            codes 20 and above represent gaps or unknown residues.
        weights: Nonnegative sequence weights of shape (num_sequences,) with a
            positive sum.
        min_coverage: Minimum fraction of total sequence weight contributed by
            standard amino acids in a column, including the threshold.

    Returns:
        A one-dimensional array of retained zero-based column indices in
        ascending order, referring to the original alignment.
    """
    valid = encoded_msa < 20
    coverage = (weights[:, None] * valid).sum(axis=0) / weights.sum()
    eligible = valid[0] & (coverage >= min_coverage)
    for j in np.flatnonzero(eligible):
        observed = encoded_msa[valid[:, j] & (weights > 0), j]
        eligible[j] = np.unique(observed).size >= 2
    return np.flatnonzero(eligible)


def calculate_mi_matrix(
    encoded_msa: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculates weighted pairwise mutual information in bits and pair depths.

    Only sequences with standard amino acids at both positions contribute to a
    pair. Marginal frequencies come from the same joint frequency table, and no
    pseudocounts are added.

    Args:
        encoded_msa: Integer array of shape (num_sequences, num_positions).
            Codes 0 through 19 represent standard amino acids; codes 20 and
            above represent gaps or unknown residues.
        weights: Nonnegative sequence weights of shape (num_sequences,). Use
            weights calculated before filtering alignment columns.

    Returns:
        A tuple (raw_scores, pair_depths) of symmetric arrays, each with shape
        (num_positions, num_positions). Raw scores have a zero diagonal and NaN
        for pairs with zero effective depth. Pair depths sum the weights of
        jointly valid sequences; their diagonal contains each column's total
        valid weight. Neither input is modified.
    """
    msa = np.asarray(encoded_msa)
    weights = np.asarray(weights, dtype=np.float64)

    # Widen residue codes before encoding pairs to avoid uint8 overflow.
    msa = msa.astype(np.int64, copy=False)
    valid = msa < 20
    n_positions = msa.shape[1]
    raw_scores = np.full((n_positions, n_positions), np.nan)
    pair_depths = np.zeros_like(raw_scores)
    np.fill_diagonal(raw_scores, 0.0)
    np.fill_diagonal(pair_depths, (weights[:, None] * valid).sum(axis=0))

    for i in range(n_positions):
        for j in range(i + 1, n_positions):
            jointly_valid = valid[:, i] & valid[:, j]
            pair_weights = weights[jointly_valid]
            depth = pair_weights.sum()
            pair_depths[i, j] = pair_depths[j, i] = depth
            if depth == 0:
                continue
            pair_codes = 20 * msa[jointly_valid, i] + msa[jointly_valid, j]
            joint_counts = np.bincount(
                pair_codes, weights=pair_weights, minlength=400
            )
            joint = joint_counts.reshape(20, 20) / depth
            independent = np.outer(joint.sum(axis=1), joint.sum(axis=0))
            positive = joint > 0
            mi = np.sum(
                joint[positive]
                * np.log2(joint[positive] / independent[positive])
            )
            raw_scores[i, j] = raw_scores[j, i] = max(float(mi), 0.0)
    return raw_scores, pair_depths


def apply_apc(raw_scores: np.ndarray) -> np.ndarray:
    """Applies average product correction using off-diagonal score means.

    Args:
        raw_scores: Symmetric pairwise score array of shape (num_positions,
            num_positions). A defined correction requires at least two
            positions, finite scores, and a nonzero off-diagonal overall mean.

    Returns:
        A new float64 array with the same shape and a zero diagonal. Each
        off-diagonal entry is reduced by the product of its row and column
        means divided by the overall mean. Negative corrected scores are
        retained. Undefined corrections give NaN off the diagonal.
    """
    n_positions = raw_scores.shape[0]
    scores = np.array(raw_scores, dtype=np.float64, copy=True)

    np.fill_diagonal(scores, 0.0)
    if n_positions < 2:
        return scores
    row_means = scores.sum(axis=1) / (n_positions - 1)
    overall_mean = row_means.mean()

    if overall_mean == 0 or not np.isfinite(overall_mean):
        scores.fill(np.nan)
    else:
        scores -= np.outer(row_means, row_means) / overall_mean
    np.fill_diagonal(scores, 0.0)

    return scores


def _calculate_chain_mi(
    encoded_msa: np.ndarray,
    chain_length_a: int,
    min_pair_depth: float,
    weights: np.ndarray | None,
    *,
    intra_chain: bool,
) -> dict:
    """汇总链 A 各位点与三个候选伙伴的平均 APC 校正互信息。

    Args:
        encoded_msa: 非负整数编码的多序列比对，首行为参考序列，链 A 在前。
            0 至 19 表示标准氨基酸。
        chain_length_a: 比对开头属于链 A 的列数。
        min_pair_depth: 两列均为标准氨基酸的序列权重之和须达到的下限。
        weights: 与输入行顺序一致的序列权重。为 None 时从完整比对计算。
        intra_chain: 为 True 时仅在 A 链内校正和选择伙伴。为 False 时在
            两条链的保留列上校正，再从 B 链选择伙伴。

    Returns:
        从 A 链原始比对列的零起始索引到得分的字典。每个得分为校正互信息
        最高的三个合格伙伴的均值。未通过筛选或合格伙伴少于三个的位点为 NaN。

    Raises:
        ValueError: 提供的权重不是每条输入序列对应一个值的一维数组。
    """
    scores = dict.fromkeys(range(chain_length_a), np.nan)
    if not len(encoded_msa):
        return scores
    if weights is None:
        weights = calculate_sequence_weights(encoded_msa)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (encoded_msa.shape[0],):
            raise ValueError("weights must have shape (num_sequences,)")
    if intra_chain:
        encoded_msa = encoded_msa[:, :chain_length_a]
    columns = select_mi_columns(encoded_msa, weights)

    a_indices = np.flatnonzero(columns < chain_length_a)
    partner_indices = a_indices if intra_chain else np.flatnonzero(columns >= chain_length_a)
    if not a_indices.size or partner_indices.size < (4 if intra_chain else 3):
        return scores

    raw_mi, pair_depths = calculate_mi_matrix(encoded_msa[:, columns], weights)
    corrected = apply_apc(raw_mi)

    for i in a_indices:
        original_a = columns[i]
        candidates = partner_indices[
            (partner_indices != i) & (pair_depths[i, partner_indices] >= min_pair_depth)
        ]
        if candidates.size < 3:
            continue
        order = np.argsort(-corrected[i, candidates], kind="stable")[:3]
        partners = candidates[order]
        scores[original_a] = corrected[i, partners].mean()

    return scores


def calculate_cross_chain_mi(
    encoded_msa: np.ndarray,
    chain_length_a: int,
    min_pair_depth: float = 100.0,
    *,
    weights: np.ndarray | None = None,
) -> dict:
    """Scores each eligible chain A position by its three strongest B partners.

    Sequence weights are calculated from the full alignment unless supplied.
    Average product correction is applied to the matrix of all retained A and B
    columns before selecting partners with sufficient effective pair depth.

    Args:
        encoded_msa: Nonempty integer alignment of shape (num_sequences,
            num_positions), with chain A followed by chain B and the reference
            sequence first. Codes 0 through 19 represent standard amino acids;
            codes 20 and above represent gaps or unknown residues.
        chain_length_a: Number of leading alignment columns belonging to
            chain A. All remaining columns belong to chain B.
        min_pair_depth: Minimum sum of sequence weights for rows valid at both
            positions of a pair, including the threshold.
        weights: Optional precomputed nonnegative sequence weights of shape
            (num_sequences,), in alignment row order, with a positive sum.
            Calculate these from the full alignment before filtering columns.
            If None, calculate weights from encoded_msa at identity threshold
            0.8.

    Returns:
        A dictionary mapping original zero-based chain A column indices to the
        mean of their three highest APC-corrected mutual information scores.
        Ineligible positions, positions with fewer than three qualifying chain B
        partners, and undefined APC scores have value NaN.

    Raises:
        ValueError: If supplied weights do not have shape (num_sequences,).
    """
    return _calculate_chain_mi(
        encoded_msa, chain_length_a, min_pair_depth, weights, intra_chain=False
    )


def calculate_intra_chain_mi(
    encoded_msa: np.ndarray,
    chain_length_a: int,
    min_pair_depth: float = 100.0,
    *,
    weights: np.ndarray | None = None,
) -> dict:
    """Scores each eligible chain A position by its three strongest A partners.

    Args:
        encoded_msa: Integer alignment with chain A first and the reference
            sequence in the first row, as in calculate_cross_chain_mi.
        chain_length_a: Number of leading columns belonging to chain A.
        min_pair_depth: Minimum effective pair depth, including the threshold.
        weights: Optional sequence weights of shape (num_sequences,). If
            omitted, weights are calculated from the full input alignment.

    Returns:
        A dictionary mapping original zero-based A column indices to the mean
        of their three highest MI scores after APC over retained A columns.
        Each position is paired only with other A positions. Positions with
        fewer than three qualifying partners, ineligible positions, and undefined
        APC scores have value NaN.

    Raises:
        ValueError: If supplied weights do not have shape (num_sequences,).
    """
    return _calculate_chain_mi(
        encoded_msa, chain_length_a, min_pair_depth, weights, intra_chain=True
    )

