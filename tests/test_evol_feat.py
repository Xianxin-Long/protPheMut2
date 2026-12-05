"""Regression checks for weighted sequence features and chain-specific DCA."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.feature_calc.calc_evol_feat import EncodedMSA, EvolEncoder, MSAEncoder
from src.utils import direct_coupling_analysis as dca
from src.utils import entropy, log_likelihood_ratio, mutual_information


def make_alignment():
    """Include a duplicate sequence to exercise sequence weighting."""
    random = np.random.default_rng(23)
    msa = random.integers(0, 20, size=(128, 8), dtype=np.uint8)
    return np.vstack((msa, msa[0]))


class WeightedEntropyTests(unittest.TestCase):
    """验证序列加权、熵及互信息在空列和缺口下的行为。"""

    def test_no_observations_give_nan_without_hiding_valid_columns(self):
        """验证空列和无可比较残基的序列对不影响同一比对中的有效值。"""
        msa = np.array([[0, 20], [1, 21], [20, 20], [21, 21]], dtype=np.uint8)
        self.assertTrue(np.isnan(entropy.pair_identity(msa[2], msa[3])))
        entropies, counts = entropy.calculate_site_entropy(msa)
        self.assertAlmostEqual(entropies[0], np.log(2) / np.log(20))
        self.assertTrue(np.isnan(entropies[1]))
        for pos, wt, mut in [(0, "A", "C"), (3, "A", "C"), (1, "A", "X"), (2, "A", "C")]:
            self.assertTrue(np.isnan(log_likelihood_ratio.calculate_substitution_score(counts, pos, wt, mut)))

    def test_mi_preserves_all_a_columns_when_partners_are_unavailable(self):
        """验证缺少伙伴、空比对与不可计算的 APC 保留原坐标和 NaN。"""
        msa = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.uint8)
        for rows in (msa, msa[:0]):
            for score in (mutual_information.calculate_intra_chain_mi,
                          mutual_information.calculate_cross_chain_mi):
                result = score(rows, 2)
                self.assertEqual(list(result), [0, 1])
                self.assertTrue(np.isnan(list(result.values())).all())
        corrected = mutual_information.apply_apc(np.zeros((2, 2)))
        np.testing.assert_array_equal(corrected, [[0, np.nan], [np.nan, 0]])

    def test_counts_and_entropy_ignore_gaps_unknowns_and_zero_weights(self):
        """核对标准氨基酸的加权计数与归一化熵。"""
        msa = np.array([
            [0, 0, 20, 20, 19],
            [1, 0, 21, 21, 19],
            [1, 1, 2, 20, 20],
            [2, 2, 3, 21, 19],
        ], dtype=np.uint8)
        weights = np.array([1.0, 0.5, 1.5, 0.0], dtype=np.float32)
        original_msa = msa.copy()
        original_weights = weights.copy()

        with patch.object(
            entropy, "calculate_sequence_weights",
            side_effect=AssertionError("Supplied weights must be reused"),
        ):
            actual_entropy, actual_counts = entropy.calculate_site_entropy(
                msa, weights=weights,
            )

        expected_counts = np.zeros((5, 20), dtype=np.float64)
        expected_counts[0, :2] = [1.0, 2.0]
        expected_counts[1, :2] = [1.5, 1.5]
        expected_counts[2, 2] = 1.5
        expected_counts[4, 19] = 1.5
        binary_entropy = -(np.log(1 / 3) / 3 + 2 * np.log(2 / 3) / 3)
        expected_entropy = np.array([
            binary_entropy / np.log(20), np.log(2) / np.log(20),
            0.0, np.nan, 0.0,
        ])
        np.testing.assert_array_equal(actual_counts, expected_counts)
        np.testing.assert_allclose(actual_entropy, expected_entropy, equal_nan=True)
        self.assertEqual(actual_counts.dtype, np.dtype(np.float64))
        np.testing.assert_array_equal(msa, original_msa)
        np.testing.assert_array_equal(weights, original_weights)

    def test_supplied_sequence_weights_match_default_entropy(self):
        """核对重复序列在预计算权重与默认加权下的输出。"""
        msa = make_alignment()
        weights = entropy.calculate_sequence_weights(msa)
        expected_entropy, expected_counts = entropy.calculate_site_entropy(msa)
        with patch.object(
            entropy, "calculate_sequence_weights",
            side_effect=AssertionError("Supplied weights must be reused"),
        ):
            actual_entropy, actual_counts = entropy.calculate_site_entropy(
                msa, weights=weights,
            )
        np.testing.assert_array_equal(actual_counts, expected_counts)
        np.testing.assert_allclose(actual_entropy, expected_entropy, equal_nan=True)

    def test_rejects_weights_with_wrong_shape(self):
        """验证权重数组须与比对中的序列行一一对应。"""
        msa = make_alignment()
        for weights in (np.ones(len(msa) - 1), np.ones((len(msa), 1)), np.array(1.0)):
            with self.subTest(shape=weights.shape):
                with self.assertRaises(ValueError):
                    entropy.calculate_site_entropy(msa, weights=weights)


class EvolEncoderTests(unittest.TestCase):
    """验证独立 A 比对和 A|B 配对比对的突变级特征。"""

    def setUp(self):
        """构造带缺口与重复行的两份比对、参考映射及确定性的拟合结果。"""
        rng = np.random.default_rng(47)
        a = rng.integers(0, 20, size=(12, 6), dtype=np.uint8)
        a[0] = [0, 20, 1, 2, 3, 4]  # A-CDEF
        # The duplicate and its 80%-identity neighbor exercise E01/E02 row weighting.
        a[1:3] = a[0]
        a[2, 3] = 5
        self.a = EncodedMSA(a, ((0, 6),), np.array([11, 0, 12, 13, 14, 15]))
        ab = rng.integers(0, 20, size=(9, 7), dtype=np.uint8)
        ab[0] = [1, 2, 20, 3, 5, 6, 7]  # CD-E | GHI
        self.ab = EncodedMSA(
            ab, ((0, 4), (4, 7)), np.array([12, 13, 0, 14, 41, 42, 45]),
        )
        self.verified = np.array([True] * 8 + [False])
        self.variants = ["D13G", "A11C", "D13V", "E14A"]
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "mutations.txt"
        self.path.write_text("".join(f"protein {v}\n" for v in self.variants))

        # Only replace the external solver. Filtering, weights and APC stay active.
        def fit(msa, weights, **kwargs):
            """用列位置生成可重现的耦合矩阵。

            Args:
                msa: 已通过真实列筛选的拟合比对。
                weights: 输入序列的真实权重。
                **kwargs: 与 plmc 对应的拟合参数。

            Returns:
                以列号外积生成的对称矩阵与模拟迭代编号。
            """
            positions = np.arange(1.0, msa.shape[1] + 1)
            raw = np.outer(positions, positions)
            np.fill_diagonal(raw, 0.0)
            return raw, 1

        self.fit = self.enterContext(patch.object(dca, "_fit_plmc", side_effect=fit))

    def test_complex_maps_each_model_to_reference_and_preserves_order(self):
        """逐行核对两份比对各自的参考位点、突变顺序和分数。"""
        encoder = EvolEncoder(
            self.path, self.a, True, paired_msa=self.ab, verified_pairs=self.verified,
        )
        encoder.encode()

        self.assertEqual(self.fit.call_count, 2)
        np.testing.assert_array_equal(encoder.intra_dca.columns, [0, 2, 3, 4, 5])
        np.testing.assert_array_equal(encoder.cross_dca.row_indices, np.arange(8))
        np.testing.assert_array_equal(encoder.cross_dca.columns, [0, 1, 3, 4, 5, 6])
        self.assertEqual([r["mutation"] for r in encoder.mutations], self.variants)
        expected_entropy, counts = entropy.calculate_site_entropy(self.a.encoded_msa)
        columns = zip(encoder.mutations, [3, 0, 3, 4], [1, None, 1, 3])
        for record, col_a, col_ab in columns:
            with self.subTest(mutation=record["mutation"]):
                wt, mut = ("ACDEFGHIKLMNPQRSTVWY".index(record[k]) for k in ("wt", "mut"))
                self.assertAlmostEqual(record["E01"], expected_entropy[col_a])
                ratio = (counts[col_a, mut] + 0.05) / (counts[col_a, wt] + 0.05)
                self.assertAlmostEqual(record["E02"], -np.log(ratio))
                self.assertAlmostEqual(record["E03"], encoder.intra_dca.scores[col_a])
                if col_ab is None:
                    self.assertTrue(np.isnan(record["E04"]))
                else:
                    self.assertAlmostEqual(record["E04"], encoder.cross_dca.scores[col_ab])

    def test_single_chain_and_unavailable_pairing_preserve_a_features(self):
        """验证缺少配对证据时链内三个特征仍等于单链对照。"""
        reference = EvolEncoder(self.path, self.a, False)
        reference.encode()
        self.assertEqual(self.fit.call_count, 1)
        for record in reference.mutations:
            self.assertTrue(np.isfinite(record["E03"]))
            self.assertTrue(np.isnan(record["E04"]))
        for paired in (None, self.ab):
            with self.subTest(paired=paired is not None):
                self.fit.reset_mock()
                encoder = EvolEncoder(self.path, self.a, True, paired_msa=paired)
                encoder.encode()
                self.assertEqual(self.fit.call_count, 1)
                for actual, expected in zip(encoder.mutations, reference.mutations):
                    for key in ("E01", "E02", "E03"):
                        self.assertAlmostEqual(actual[key], expected[key])
                    self.assertTrue(np.isnan(actual["E04"]))

    def test_paired_only_input_scores_e04_in_both_call_forms(self):
        """验证两种配对比对调用方式都只产生跨链得分。"""
        for msa, paired in ((None, self.ab), (self.ab, None)):
            with self.subTest(legacy=msa is self.ab):
                self.fit.reset_mock()
                encoder = EvolEncoder(
                    self.path, msa, True, paired_msa=paired, verified_pairs=self.verified,
                )
                encoder.encode()
                self.assertEqual(self.fit.call_count, 1)
                self.assertIsNone(encoder.intra_dca)
                for record, column in zip(encoder.mutations, [1, None, 1, 3]):
                    self.assertTrue(all(np.isnan(record[key]) for key in ("E01", "E02", "E03")))
                    if column is None:
                        self.assertTrue(np.isnan(record["E04"]))
                    else:
                        self.assertAlmostEqual(record["E04"], encoder.cross_dca.scores[column])

    def test_empty_alignment_after_coverage_filtering_preserves_missing_scores(self):
        """首行未通过覆盖率时，即使同源序列合格也不能替代参考序列。"""
        source = MSAEncoder(["query", "homolog"], ["----", "ACDE"], [(0, 4)])
        source.filter_msa_by_coverage()
        self.assertEqual(source.headers, [])
        alignment = source.encode_msa()
        self.assertEqual(alignment.encoded_msa.shape, (0, 4))
        encoder = EvolEncoder(self.path, alignment, False)
        encoder.encode()
        self.fit.assert_not_called()
        for record in encoder.mutations:
            self.assertTrue(all(np.isnan(record[key]) for key in ("E01", "E02", "E03", "E04")))

    def test_unusable_chain_layout_or_reference_map_preserves_other_alignment(self):
        """用有效双分支得分核对单份比对坐标失效时的数值与缺失位置。"""
        reference = EvolEncoder(
            self.path, self.a, True, paired_msa=self.ab, verified_pairs=self.verified,
        )
        reference.encode()
        for bad_a, alignment, layouts in (
            (True, self.a, (((0, 5),), ((0, 2), (1, 6)))),
            (False, self.ab, (((0, 7),), ((0, 4), (5, 7)), ((0, 7), (7, 7)))),
        ):
            invalid_inputs = [
                EncodedMSA(alignment.encoded_msa, layout, alignment.reference_positions)
                for layout in layouts
            ]
            width = alignment.encoded_msa.shape[1]
            for positions in (np.array([1]), np.zeros(width, dtype=int)):
                invalid_inputs.append(EncodedMSA(
                    alignment.encoded_msa, alignment.chain_slices, positions,
                ))
            missing = ("E01", "E02", "E03") if bad_a else ("E04",)
            for invalid in invalid_inputs:
                with self.subTest(
                    bad_a=bad_a, layout=invalid.chain_slices, positions=invalid.reference_positions,
                ):
                    self.fit.reset_mock()
                    encoder = EvolEncoder(
                        self.path, invalid if bad_a else self.a, True,
                        paired_msa=self.ab if bad_a else invalid, verified_pairs=self.verified,
                    )
                    encoder.encode()
                    self.assertEqual(self.fit.call_count, 1)
                    for actual, expected in zip(encoder.mutations, reference.mutations, strict=True):
                        self.assertEqual(actual["mutation"], expected["mutation"])
                        for feature in ("E01", "E02", "E03", "E04"):
                            target = np.nan if feature in missing else expected[feature]
                            np.testing.assert_allclose(actual[feature], target, equal_nan=True)

    def test_unknown_mutant_only_masks_substitution_specific_score(self):
        """验证未知突变型只影响 E02，同位点的熵和 DCA 仍使用参考残基。"""
        encoded = MSAEncoder(["query"], ["AXBZ-"], [(0, 5)]).encode_msa()
        np.testing.assert_array_equal(encoded.encoded_msa[0], [0, 21, 21, 21, 20])
        self.path.write_text("protein D13X\nprotein D13G\n")
        features = EvolEncoder(self.path, self.a, False)
        features.encode()
        unknown, standard = features.mutations
        self.assertTrue(np.isnan(unknown["E02"]))
        self.assertTrue(np.isfinite(standard["E02"]))
        for key in ("E01", "E03"):
            self.assertEqual(unknown[key], standard[key])


if __name__ == "__main__":
    unittest.main()
