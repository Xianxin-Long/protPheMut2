"""Regression checks for chain-specific DCA fits, APC and partner mapping."""

import os
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
from Bio import SeqIO

from src.feature_calc.calc_evol_feat import EvolEncoder, MSAEncoder, MSAParser
from src.utils import direct_coupling_analysis as dca


def make_msa(length, invariant=()):
    """生成固定种子的十二行合成比对。

    Args:
        length: 比对列数。
        invariant: 固定为同一氨基酸的列索引。

    Returns:
        以标准氨基酸整数编码的二维数组。
    """
    rng = np.random.default_rng(47)
    msa = rng.integers(0, 20, size=(12, length), dtype=np.uint8)
    msa[:, list(invariant)] = 0
    return msa


class DirectCouplingTests(unittest.TestCase):
    """检查列筛选、质量门槛，以及从拟合矩阵到 DCA 得分的计算。"""

    def test_column_filter_uses_fitted_rows_and_includes_80_percent_coverage(self):
        """验证覆盖率含边界，并仅用参与拟合的正权重行判断变异。"""
        rows = np.array([[0, 20, 0, 0],
                         [1,  0, 1, 0],
                         [20, 1, 1, 0],
                         [2,  2, 2, 1]], dtype=np.uint8)
        # The query is outside this split. Its last residue cannot make that
        # column variable, and its gap excludes the third column.
        query = np.array([0, 0, 20, 1], dtype=np.uint8)
        columns, coverage = dca._select_dca_columns(rows, query, np.array([3., 1., 1., 0.]))
        np.testing.assert_allclose(coverage, [0.8, 0.4, 1.0, 1.0])
        np.testing.assert_array_equal(columns, [0])

    def test_binary_pair_norms_remove_gauge_offsets_and_include_gap(self):
        """验证二进制模型中含缺口的耦合矩阵与成功拟合的迭代数。"""
        msa = make_msa(3)
        weights = np.ones(len(msa))

        def write_model(command, **kwargs):
            """模拟 plmc 并写入可独立计算范数的参数文件。

            Args:
                command: 带输出路径的 plmc 调用参数。
                **kwargs: subprocess.run 的其他调用参数。

            Returns:
                包含最后迭代编号和收敛状态的模拟进程结果。
            """
            self.assertNotIn("-g", command)
            alphabet = b"-ACDEFGHIKLMNPQRSTVWY"
            q = len(alphabet)
            state = np.arange(q)
            model_path = Path(command[command.index("-o") + 1])
            with model_path.open("wb") as output:
                np.array([3, q, len(msa), 0, 50], np.int32).tofile(output)
                parameters = [0.2, 0.01, 16, 0, weights.sum()]
                np.array(parameters, np.float32).tofile(output)
                output.write(alphabet)
                weights.astype(np.float32).tofile(output)
                output.write(b"ACD")
                np.arange(1, 4, dtype=np.int32).tofile(output)
                # Nonzero frequencies expose a reader that starts one block early.
                np.full(2 * 3 * q + 3 * q * q, 0.25, np.float32).tofile(output)
                for strength in [1, 2, 3]:
                    coupling = state[:, None] + 2 * state[None, :]
                    coupling[0, 0] += strength  # gap-gap contributes to the norm
                    coupling.astype(np.float32).tofile(output)
            status = "50\t0.004\nGradient optimization: Minimization success\n"
            return subprocess.CompletedProcess(command, 0, status)

        with patch.object(subprocess, "run", side_effect=write_model):
            raw, iterations = dca._fit_plmc(
                msa, weights, plmc_path="plmc", lambda_h=0.01, lambda_j=16,
                max_iterations=50, num_threads=1,
            )
        self.assertEqual(iterations, 50)
        # Double-centering e_gap e_gap^T gives an outer product with norm 20/21.
        expected = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]]) * (20 / 21)
        np.testing.assert_allclose(raw, expected)

    def test_intra_chain_ignores_self_and_retains_nearby_residues(self):
        """验证链内伙伴排除位点自身并保留序列邻近残基。"""
        msa = make_msa(5, invariant=(1,))
        raw = np.array([[0, 8, 2, 4], [8, 0, 4, 2],
                        [2, 4, 0, 8], [4, 2, 8, 0]], dtype=float)
        with patch.object(dca, "_fit_plmc", return_value=(raw, 10)):
            result = dca.calculate_intra_chain_dca(msa)

        self.assertEqual(set(result.scores), set(range(5)))
        self.assertTrue(np.isnan(result.scores[1]))
        self.assertEqual(result.iterations, 10)
        self.assertNotIn(1, result.partners)
        self.assertEqual([p.column for p in result.partners[2]], [0, 3, 4])
        # Every row has off-diagonal mean 14/3, so APC subtracts 14/3.
        expected = np.array([8, 4, 2]) - 14 / 3
        np.testing.assert_allclose(
            [p.corrected_score for p in result.partners[2]], expected,
        )
        self.assertAlmostEqual(result.scores[2], expected.mean())

    def test_cross_chain_corrects_full_model_before_selecting_signed_top3(self):
        """验证拼接比对在完整矩阵上做 APC 后才选 B 链伙伴。"""
        msa = make_msa(8, invariant=(1, 4))
        raw = np.array([
            [0, 40, 1, 2, 3, 4],
            [40, 0, 6, 4, 8, 1],
            [1, 6, 0, 20, 8, 16],
            [2, 4, 20, 0, 15, 17],
            [3, 8, 8, 15, 0, 9],
            [4, 1, 16, 17, 9, 0],
        ], dtype=float)
        with patch.object(dca, "_fit_plmc", return_value=(raw, None)) as fit:
            result = dca.calculate_cross_chain_dca(
                msa, 3, verified_pairs=np.ones(len(msa), dtype=bool),
                reference_positions=np.array([1, 2, 3, 432, 433, 440, 480, 501]),
            )

        self.assertEqual(fit.call_args.args[0].shape, (len(msa), 6))
        self.assertEqual(set(result.scores), {0, 1, 2})
        self.assertTrue(np.isnan(result.scores[1]))
        # B column 1 is invariant. B-local original columns are 0, 2, 3, 4.
        partners = result.partners[0]
        self.assertEqual([p.column for p in partners], [4, 3, 0])
        self.assertEqual([p.reference_position for p in partners], [501, 480, 432])
        np.testing.assert_array_equal([p.raw_score for p in partners], [4, 3, 1])
        # A0 row sum = 50. Partner row sums = 47, 43 and 51. Matrix sum = 308.
        expected = np.array([4, 3, 1]) - (50 / 5) * (
            np.array([47, 43, 51]) / 5
        ) / (308 / 30)
        np.testing.assert_allclose([p.corrected_score for p in partners], expected)
        self.assertAlmostEqual(result.scores[0], expected.mean())
        self.assertLess(result.scores[0], 0)

    def test_insufficient_cross_chain_partners_returns_missing(self):
        """验证伙伴数不足时保留 A 链各位点及其缺失得分。"""
        msa = make_msa(5)
        with patch.object(dca, "_fit_plmc") as fit:
            result = dca.calculate_cross_chain_dca(
                msa, 3, verified_pairs=np.ones(len(msa), dtype=bool),
            )
        fit.assert_not_called()
        self.assertEqual(set(result.scores), {0, 1, 2})
        self.assertTrue(all(np.isnan(value) for value in result.scores.values()))

    def test_unverified_alignment_cannot_produce_cross_chain_scores(self):
        """验证缺少逐行布尔配对验证时直接保留 NaN。"""
        msa = make_msa(8)
        for mask in (None, np.ones(len(msa) - 1, dtype=bool), np.ones(len(msa), dtype=int)):
            with self.subTest(mask=mask), patch.object(dca, "_fit_plmc") as fit:
                result = dca.calculate_cross_chain_dca(msa, 4, verified_pairs=mask)
                fit.assert_not_called()
                self.assertEqual(set(result.scores), set(range(4)))
                self.assertTrue(all(np.isnan(value) for value in result.scores.values()))
                self.assertNotIn("missing_reasons", vars(result))
                self.assertNotIn("fit_status", vars(result))

    def test_cross_fit_uses_distinct_verified_rows_with_both_chain_blocks(self):
        """验证跨链拟合只使用通过配对验证且去重后的完整行。"""
        paired = make_msa(8)
        padded = paired[2].copy()
        padded[4:] = 20
        unverified = np.full(8, 19, dtype=np.uint8)
        msa = np.vstack((paired, paired[1], padded, unverified))
        verified = np.ones(len(msa), dtype=bool)
        verified[-1] = False
        raw = np.ones((8, 8)) - np.eye(8)
        with patch.object(dca, "_fit_plmc", return_value=(raw, None)) as fit:
            dca.calculate_cross_chain_dca(msa, 4, verified_pairs=verified)
        fitted_msa, weights = fit.call_args.args[:2]
        np.testing.assert_array_equal(fitted_msa, paired)
        np.testing.assert_array_equal(weights, np.ones(len(paired)))

    def test_effective_depth_gate_uses_number_of_retained_columns(self):
        """验证每列有效深度低于阈值时不进行拟合。"""
        msa = make_msa(5, invariant=(1,))
        settings = dca.DCASettings(min_neff_per_column=3.1)
        with patch.object(dca, "_fit_plmc") as fit:
            result = dca.calculate_intra_chain_dca(msa, settings=settings)
        fit.assert_not_called()
        self.assertAlmostEqual(result.neff_per_column, 12 / 4)
        self.assertTrue(all(np.isnan(value) for value in result.scores.values()))

    def test_disagreeing_disjoint_halves_fail_top3_stability(self):
        """验证两个不相交半样本的前三伙伴重合不足时得分为 NaN。"""
        msa = make_msa(7)
        forward = 5.0 * (np.ones((7, 7)) - np.eye(7))
        forward[0, 1:] = forward[1:, 0] = [8, 7, 6, 3, 2, 1]
        reverse = forward.copy()
        reverse[0, 1:] = reverse[1:, 0] = forward[0, :0:-1]
        settings = dca.DCASettings(min_half_overlap=1 / 3)
        fits = [(forward, None), (forward, None), (reverse, None)]
        with patch.object(dca, "_fit_plmc", side_effect=fits) as fit:
            result = dca.calculate_cross_chain_dca(
                msa, 1, verified_pairs=np.ones(len(msa), dtype=bool), settings=settings,
            )
        left, right = (call.args[0] for call in fit.call_args_list[1:])
        self.assertEqual(len(left) + len(right), len(msa))
        self.assertTrue({tuple(row) for row in left}.isdisjoint(map(tuple, right)))
        self.assertEqual(result.half_overlap[0], 0.0)
        self.assertTrue(np.isnan(result.scores[0]))

    def test_zero_apc_denominator_and_failed_fit_preserve_missingness(self):
        """验证 APC 分母为零或拟合失败时保留缺失值。"""
        msa = make_msa(4)
        for fit_result in [(np.zeros((4, 4)), 8), None]:
            with self.subTest(fit_returned_model=fit_result is not None):
                with patch.object(dca, "_fit_plmc", return_value=fit_result):
                    result = dca.calculate_intra_chain_dca(msa)
                self.assertEqual(set(result.scores), set(range(4)))
                self.assertTrue(all(np.isnan(value) for value in result.scores.values()))


class RealAlignmentDCATests(unittest.TestCase):
    """用仓库中的真实比对检查链内和跨链拟合。"""

    @classmethod
    def setUpClass(cls):
        """定位真实输入和 plmc 可执行文件。"""
        root = Path(dca.__file__).resolve().parents[2]
        cls.data = root / "data"
        name = "plmc.exe" if os.name == "nt" else "plmc"
        if not (root / "tools" / "plmc" / "bin" / name).is_file() and not shutil.which(name):
            raise unittest.SkipTest("Real-alignment tests require a native plmc executable")

    def check_partner_means(self, result, sites, partner_positions, intra):
        """核对前三伙伴的坐标、得分排序和位点均值。

        Args:
            result: 真实比对的 DCA 拟合结果。
            sites: 应有有效得分的 A 链列索引。
            partner_positions: 伙伴链的参考位置数组。
            intra: 是否检查链内伙伴排除位点自身。
        """
        self.assertGreater(result.iterations, 0)
        self.assertEqual(set(result.partners), set(sites))
        for i in sites:
            partners = result.partners[i]
            self.assertEqual(len({p.column for p in partners}), 3)
            if intra:
                self.assertNotIn(i, [p.column for p in partners])
            for partner in partners:
                self.assertEqual(partner.reference_position, partner_positions[partner.column])
                self.assertGreaterEqual(partner.raw_score, 0)
            signed = np.array([p.corrected_score for p in partners])
            self.assertTrue(np.isfinite(signed).all())
            self.assertTrue((np.diff(signed) <= 0).all())
            self.assertAlmostEqual(result.scores[i], signed.mean())

    def test_independent_pten_window(self):
        """核对 PTEN 参考窗口的得分与未收敛拟合的缺失值。"""
        parser = MSAParser(str(self.data / "PTEN" / "PTEN.a3m"))
        reference = str(SeqIO.read(self.data / "PTEN" / "PTEN.fasta", "fasta").seq)
        self.assertEqual(reference, parser.aligned_sequences[0])
        encoder = MSAEncoder(parser.headers, parser.aligned_sequences, parser.chain_slices)
        encoder.deduplicate_msa()
        encoder.filter_msa_by_coverage()
        # Uniformly sample alignment order, always including the reference.
        indices = np.linspace(0, len(encoder.headers) - 1, 512, dtype=int)
        positions = np.arange(61, 69)
        window = MSAEncoder(
            [encoder.headers[i] for i in indices],
            [encoder.aligned_sequences[i][60:68] for i in indices],
            [(0, len(positions))],
        ).encode_msa(reference_positions=positions)
        features = EvolEncoder(self.data / "PTEN" / "PTEN_mutations.txt", window, False)
        features.encode()
        result = features.intra_dca
        self.assertEqual(result.n_input, 512)
        self.assertEqual(len(result.row_indices), 324)
        self.assertGreater(result.n_eff, 100)
        self.assertTrue((result.coverage >= 0.8).all())
        np.testing.assert_array_equal(result.reference_positions, positions)
        np.testing.assert_array_equal(result.columns, np.arange(len(positions)))
        self.check_partner_means(result, range(len(positions)), positions, intra=True)
        self.assertEqual([p.reference_position for p in result.partners[0]], [63, 66, 64])
        self.assertAlmostEqual(result.scores[0], 0.02414, places=4)
        h61 = [row for row in features.mutations if row["position"] == 61]
        self.assertEqual({row["mutation"] for row in h61}, {"H61Q", "H61Y", "H61R", "H61L"})
        for row in h61:
            self.assertAlmostEqual(row["E03"], result.scores[0])
            self.assertTrue(np.isnan(row["E04"]))

        limited = dca.calculate_intra_chain_dca(
            window.encoded_msa, settings=dca.DCASettings(max_iterations=1),
        )
        self.assertIsNone(limited.iterations)
        self.assertTrue(np.isnan(list(limited.scores.values())).all())

    def test_verified_pik3ca_pik3r1_pairs(self):
        """核对 7MYN 配对比对的去重行、伙伴坐标与突变得分映射。"""
        parser = MSAParser(str(self.data / "7MYN" / "7MYN_paired.a3m"))
        fasta = list(SeqIO.parse(self.data / "7MYN" / "7MYN.fasta", "fasta"))
        reference = [str(record.seq) for record in fasta]
        self.assertEqual(parser.chain_lengths, list(map(len, reference)))
        self.assertEqual(parser.aligned_sequences[0], "".join(reference))
        # UniProt reviewed PIK3CA/PIK3R1 entries in human, cow and mouse.
        verified = [("P42336", "P27986"), ("P32871", "P23727"), ("P42337", "P26450")]
        records = []
        for first, second in verified:
            hits = []
            for index, header in enumerate(parser.headers):
                fields = header.split()
                if len(fields) == 20 and (fields[0], fields[10]) == (
                    "UniRef100_" + first, "UniRef100_" + second
                ):
                    hits.append(index)
            self.assertEqual(len(hits), 1)
            records.append(hits[0])
        self.assertEqual(parser.aligned_sequences[records[0]], parser.aligned_sequences[0])
        # Include an unaudited pairing and the redundant verified human hit.
        indices = [0, 1, *records]
        pairs_msa = MSAEncoder(
            [parser.headers[i] for i in indices],
            [parser.aligned_sequences[i] for i in indices],
            parser.chain_slices,
        ).encode_msa()
        length_a, length_b = parser.chain_lengths
        valid = np.array([True, False, True, True, True])
        features = EvolEncoder(
            self.data / "7MYN" / "PI3KA_mutations.txt", None, True,
            paired_msa=pairs_msa, verified_pairs=valid,
        )
        features.encode()
        result = features.cross_dca
        np.testing.assert_array_equal(result.row_indices, [0, 3, 4])
        np.testing.assert_allclose(result.weights, np.full(3, 1 / 3))
        self.assertAlmostEqual(result.n_eff, 1)
        sites = result.columns[result.columns < length_a]
        self.assertEqual(len(sites), 14)
        self.assertEqual(len(result.columns) - len(sites), 42)
        np.testing.assert_array_equal(result.reference_positions,
                                      np.r_[1:length_a + 1, 1:length_b + 1])
        finite_sites = {i for i, score in result.scores.items() if np.isfinite(score)}
        self.assertEqual(finite_sites, set(sites))
        self.assertTrue(all(np.isnan(result.scores[i]) for i in set(range(length_a)) - set(sites)))
        self.check_partner_means(result, sites, np.arange(1, length_b + 1), intra=False)
        s66 = [row for row in features.mutations if row["position"] == 66]
        self.assertEqual({row["mutation"] for row in s66}, {"S66F", "S66Y"})
        for row in s66:
            self.assertAlmostEqual(row["E04"], result.scores[65])
            self.assertTrue(np.isnan(row["E03"]))


if __name__ == "__main__":
    unittest.main()
