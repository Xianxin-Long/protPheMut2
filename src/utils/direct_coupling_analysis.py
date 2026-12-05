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
    """控制 plmc 拟合与质量检查。默认正则化系数来自 plmc 的测试预设。

    Attributes:
        lambda_h: 单位点场参数的正则化系数，取正值。
        lambda_j: 位点对耦合参数的正则化系数，取正值。
        max_iterations: 优化器最大迭代次数，取正整数。
        num_threads: plmc 使用的 OpenMP 线程数，取正整数。
        plmc_path: 可执行文件路径。为 None 时优先使用项目所附程序，再从 PATH 查找。
        min_neff_per_column: 有效序列数与保留列数之比的下限。为 None 时跳过深度检查。
        min_half_overlap: 两个不相交半样本拟合结果中，前三伙伴需共有的最低比例。
            为 None 时跳过此项检查，任一半样本缺少得分时该位点未通过检查。
        split_seed: 随机划分两个半样本所用的种子。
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
    """记录前三伙伴之一的坐标与耦合分数，链内伙伴在 A 链，跨链伙伴在 B 链。

    Attributes:
        column: 伙伴在所属链过滤前比对中的列索引，从 0 开始。
        reference_position: 伙伴在所属链参考序列中的位置，从 1 开始。
        raw_score: 零和规范下耦合矩阵的 Frobenius 范数。
        corrected_score: 经平均乘积校正（APC）后的有符号分数。
    """

    column: int  # Zero-based column within the partner chain, before filtering.
    reference_position: int  # One-based position in the supplied reference map.
    raw_score: float
    corrected_score: float


@dataclass
class DCAResult:
    """保存 DCA 位点得分、伙伴坐标和拟合质量信息。

    Attributes:
        scope: 拟合范围，A 表示链内比对，A|B 表示双链拼接比对。
        settings: 此次拟合使用的参数和质量阈值。
        reference_positions: 所有原始比对列对应的链内参考位置。截短或不连续的
            构建体需在调用时提供其完整参考映射。
        chain_length_a: 过滤前属于 A 链的列数。
        n_input: 行筛选和去重前的输入序列数。
        scores: 原始 A 链列索引（从 0 开始）到前三伙伴校正分数均值的映射，
            缺失或未通过质量检查的得分为 NaN。
        missing_reasons: 各缺失得分对应的原因，键与 scores 一致。
        partners: 通过完整比对拟合获得的各位点前三伙伴，按校正分数降序排列。
        row_indices: 拟合所用去重序列在原始比对中的行索引。
        weights: 与 row_indices 顺序相同的序列权重。
        columns: 保留用于拟合的原始比对列索引，从 0 开始。
        coverage: 每个原始列中标准氨基酸所占的加权比例。
        fit_status: 拟合器的状态或失败原因，未执行拟合时为初始状态。
        half_overlap: 两个半样本的前三伙伴交集所占比例，无法比较时为 NaN。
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
        """用于拟合的有效序列数，等于去重后各行权重之和。"""
        return float(self.weights.sum())

    @property
    def neff_per_column(self) -> float:
        """每个保留列对应的有效序列数，未保留任何列时为 NaN。"""
        return self.n_eff / len(self.columns) if self.columns.size else np.nan


def _read_pair_norms(model_path, length, weights, q, fit_status):
    """从 plmc v2 的 float32 模型中提取零和规范下的位点对耦合范数。

    Args:
        model_path: plmc 写出的二进制模型路径。
        length: 拟合比对的列数。
        weights: 拟合输入的序列权重，用其倒数核验模型中保存的邻居数。
        q: 字母表中的状态数，含缺口状态。
        fit_status: 通过文件大小和权重校验后返回的优化状态。

    Returns:
        二元组，含对称的 Frobenius 范数矩阵和状态字符串。文件缺失、大小
        不符或模型权重不匹配时，矩阵为 None，状态字符串给出原因。
    """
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
    """拟合加权的 21 状态 Potts 模型并读取零和规范下的耦合范数。

    Args:
        encoded_msa: 已筛选列的二维比对，列按拟合顺序排列。编码 0 至 19
            对应 ACDEFGHIKLMNPQRSTVWY，20 表示缺口。
        weights: 每条输入序列的权重，按比对行序排列。
        plmc_path: plmc 可执行文件路径，为 None 时依次查询项目所附程序和 PATH。
        lambda_h: 单位点场参数的正则化系数。
        lambda_j: 位点对耦合参数的正则化系数。
        max_iterations: 优化器最大迭代次数。
        num_threads: 分配给 plmc 的 OpenMP 线程数。

    Returns:
        二元组，含对称的耦合范数矩阵和收敛状态。程序启动、优化或模型文件
        校验失败时返回 None 和失败原因。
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
    """生成或验证各比对列到链内参考位置的映射。

    Args:
        query: 首行参考序列的整数编码。20 表示缺口，未知残基占一个参考位置。
        length_a: 属于 A 链的前导列数，后续列的参考位置独立编号。
        reference_positions: 每一列的显式整数参考位置，为 None 时按各链顺序推算。

    Returns:
        与 query 形状相同的参考位置数组。自动编号从 1 开始，缺口标记为 0。

    Raises:
        ValueError: 显式映射形状不符、元素类型不是整数，或标准残基的位置小于 1。
    """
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
    """选择参考残基有效、加权覆盖率至少 80% 且有变异的比对列。

    Args:
        rows: 参与拟合的编码比对行，编码 0 至 19 为标准氨基酸。
        query: 完整比对的参考行，用于判断每列参考残基是否有效。
        weights: 与 rows 对齐的序列权重，正权重行参与变异判定。

    Returns:
        二元组，含保留列的原始零起始索引，以及所有输入列的加权覆盖率。
    """
    valid = rows < 20
    coverage = np.average(valid, axis=0, weights=weights)
    eligible = (query < 20) & (coverage >= 0.8)
    positive = weights > 0
    for col in np.flatnonzero(eligible):
        residues = rows[positive & valid[:, col], col]
        eligible[col] = np.unique(residues).size >= 2
    return np.flatnonzero(eligible), coverage


def _apply_dca_apc(raw: np.ndarray) -> np.ndarray | None:
    """使用非对角元素的行均值与全局均值对耦合范数进行 APC 校正。

    Args:
        raw: 以保留位点为行和列的对称 Frobenius 范数矩阵。

    Returns:
        对角线为零的校正矩阵。全局均值非有限或不大于 1e-12 时返回 None。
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


def _record_top3(raw, corrected, a_sites, candidates, offset, result):
    """按有符号 APC 得分排序，将前三伙伴及其均值写入结果。

    Args:
        raw: 保留列之间的原始 Frobenius 范数矩阵。
        corrected: 与 raw 对齐的 APC 校正分数矩阵。
        a_sites: 待评分 A 链位点在保留列中的索引。
        candidates: 候选伙伴在保留列中的索引，排序前排除位点自身。
        offset: 伙伴链在原始拼接比对中的起始列，用于换算链内列索引。
        result: 就地更新伙伴记录、位点得分及缺失原因的对象。
    """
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
    """在指定行上拟合并记录结果，完整样本和半样本共用相同的参考坐标。

    Args:
        msa: 以首行为参考序列的完整编码比对。
        row_indices: 本次拟合所用序列在 msa 中的原始行索引。
        result: 就地写入筛选结果、拟合状态、位点得分及缺失原因的对象。
    """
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
    """筛选并去重输入序列，计算 A 链各位点的链内或跨链耦合得分。

    Args:
        encoded_msa: 整数编码的多序列比对，首行为参考序列，A 链在前。
        length_a: 原始比对中属于 A 链的前导列数。
        scope: A 表示仅拟合 A 链，A|B 表示拟合经验证的双链配对比对。
        verified_pairs: 跨链模式中按输入行序提供的配对验证布尔掩码。
            为 None 时跨链得分记为缺失。
        reference_positions: 按输入列顺序给出的链内参考位置，或 None 以自动编号。
        settings: plmc 参数、深度阈值和半样本稳定性检查设置。

    Returns:
        含原始 A 链各列得分、缺失原因、伙伴和质量信息的 DCAResult。

    Raises:
        ValueError: 参考位置映射无效，或跨链验证掩码的形状或类型不符。
    """
    msa = np.asarray(encoded_msa)
    n_rows, length = msa.shape
    query = msa[0] if n_rows else np.full(length, 20)
    positions = _reference_map(query, length_a, reference_positions)

    def empty_result():
        """创建用于一次拟合的结果对象。

        Returns:
            共享当前输入的参考坐标，每个 A 链位点的初始得分均为 NaN 的 DCAResult。
        """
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
    """在独立检索的 A 链比对上计算链内 DCA 特征 E03。

    Args:
        encoded_msa: A 链的二维整数编码比对，首行为参考序列。
        chain_length_a: A 链的比对列数，省略时使用输入比对的完整宽度。
        reference_positions: 每列对应的链内参考位置。截短或不连续构建体应提供
            完整参考序列中从 1 开始的位置，为 None 时按去缺口的参考行编号。
        settings: 拟合和质量检查设置。未设置深度或稳定性阈值时，相应检查未评估。

    Returns:
        含 A 链位点得分和伙伴的 DCAResult。得分无量纲，同一位点的替换共享该值。

    Raises:
        ValueError: 提供的 A 链长度与比对宽度不一致，或参考位置映射无效。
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
    """在配对的 A|B 拼接比对上计算跨链 DCA 特征 E04。

    Args:
        encoded_msa: A 在前、B 在后的二维编码比对，第 0 行为映射到构建体的参考序列。
        chain_length_a: A 链占据的前导列数，余下的列属于 B 链。
        verified_pairs: 逐行布尔掩码，表示上游已核实参考映射、同源蛋白身份、
            物种及旁系同源关系。去重加权前排除未经验证或仅含单链残基的行。
        reference_positions: 按 A、B 顺序给出的链内参考位置。为 None 时，
            对各链去除缺口后的参考序列分别从 1 开始编号。
        settings: 拟合、有效深度和半样本稳定性检查设置。

    Returns:
        含各 A 链位点得分和 B 链伙伴的 DCAResult。先对所有保留列做 APC 校正，
        再选择 B 链伙伴。缺少验证掩码或已验证的参考行时，各位点得分为 NaN。

    Raises:
        ValueError: 链的分界未给两条链各留至少一列、验证掩码格式错误或参考映射无效。
    """
    if not 0 < chain_length_a < encoded_msa.shape[1]:
        raise ValueError("A paired alignment must contain columns for both A and B")
    return _calculate_chain_dca(
        encoded_msa, chain_length_a, "A|B", verified_pairs, reference_positions, settings,
    )
