"""Regression checks for mutation parsing and biophysical feature encoding."""

from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.feature_calc.calc_biophys_feat import BiophysEncoder


class BiophysEncoderTests(unittest.TestCase):
    """核对突变输入顺序、重新读取和六项物化差值。"""

    def setUp(self):
        """为本例创建临时突变文件路径。"""
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "mutations.txt"

    def write_mutations(self, content):
        """写入供编码器读取的临时突变表。

        Args:
            content: 以空白分隔标识符和单氨基酸替换的文本。

        Returns:
            写入的文件路径。
        """
        self.path.write_text(content, encoding="utf-8")
        return self.path

    def test_read_preserves_record_order_and_metadata(self):
        """读取后保留位置、氨基酸及文件中的记录顺序。"""
        encoder = BiophysEncoder(self.write_mutations(
            "protein_a\tA42V\nprotein_b   G7P\n"
        ))
        self.assertEqual(encoder.mutations, [
            {"mutation": "A42V", "wt": "A", "position": 42, "mut": "V"},
            {"mutation": "G7P", "wt": "G", "position": 7, "mut": "P"},
        ])

    def test_successful_reload_replaces_previously_encoded_records(self):
        """成功重读时用新记录替换旧特征。"""
        encoder = BiophysEncoder(self.write_mutations("protein A1V\n"))
        encoder.encode()
        self.write_mutations("protein G2P\n")
        encoder.read_mutations(self.path)
        self.assertEqual(encoder.mutations, [
            {"mutation": "G2P", "wt": "G", "position": 2, "mut": "P"},
        ])

    def test_failed_reload_preserves_all_previously_encoded_records(self):
        """输入格式错误时保留原有记录及特征。"""
        encoder = BiophysEncoder(self.write_mutations(
            "protein A1V\nprotein D2K\n"
        ))
        encoder.encode()
        previous_records = deepcopy(encoder.mutations)
        self.write_mutations("protein G7P\nbad\n")
        with self.assertRaises(ValueError):
            encoder.read_mutations(self.path)
        self.assertEqual(encoder.mutations, previous_records)

    def test_empty_reload_clears_records_and_can_be_encoded(self):
        """空文件产生可再次编码的空列表。"""
        encoder = BiophysEncoder(self.write_mutations("protein A1V\n"))
        self.write_mutations("")
        encoder.read_mutations(self.path)
        encoder.encode()
        self.assertEqual(encoder.mutations, [])

    def test_encodes_signed_changes_for_all_six_features(self):
        """用手算数值核对六项特征的量表及差值方向。"""
        # Expected values are hand-calculated, independently of the code's tables.
        examples = (
            ("A1V", (2.4, 44.0, 0.0, 0.0, 0.0, 0.0)),
            ("D2K", (-0.4, 60.0, 2.0, 0.0, 0.0, 0.0)),
            ("F3A", (-1.0, -88.0, 0.0, -1.0, 0.0, 0.0)),
            ("A4P", (-3.4, 14.4, 0.0, 0.0, 1.0, 0.0)),
            ("P5A", (3.4, -14.4, 0.0, 0.0, -1.0, 0.0)),
            ("A6G", (-2.2, -27.5, 0.0, 0.0, 0.0, 1.0)),
            ("G7A", (2.2, 27.5, 0.0, 0.0, 0.0, -1.0)),
            ("W8W", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        )
        encoder = BiophysEncoder(self.write_mutations("".join(
            "protein " + mutation + "\n" for mutation, _ in examples
        )))
        encoder.encode()
        self.assertEqual(len(encoder.mutations), len(examples))
        for record, (mutation, expected_features) in zip(encoder.mutations, examples):
            with self.subTest(mutation=mutation):
                self.assertEqual(record["mutation"], mutation)
                for index, expected in enumerate(expected_features, start=1):
                    self.assertAlmostEqual(record[f"P{index:02d}"], expected)

    def test_repeated_encode_is_idempotent_and_retains_metadata(self):
        """再次编码的结果与第一次一致，并保留输入标识。"""
        encoder = BiophysEncoder(self.write_mutations("protein G7P\n"))
        metadata = deepcopy(encoder.mutations[0])
        encoder.encode()
        previous_records = deepcopy(encoder.mutations)
        encoder.encode()
        self.assertEqual(encoder.mutations, previous_records)
        self.assertEqual(
            {key: encoder.mutations[0][key] for key in metadata}, metadata
        )

    def test_unknown_residue_keeps_row_and_only_its_features_are_missing(self):
        """验证非标准残基写入 NaN，后续有效替换仍可编码。"""
        encoder = BiophysEncoder(self.write_mutations("protein A1X\nprotein X2P\nprotein P3G\n"))
        encoder.encode()
        self.assertEqual([r["mutation"] for r in encoder.mutations], ["A1X", "X2P", "P3G"])
        for row in encoder.mutations[:2]:
            self.assertTrue(all(math.isnan(row[f"P{i:02}"]) for i in range(1, 7)))
        self.assertEqual(encoder.mutations[2]["P05"], -1.0)


if __name__ == "__main__":
    unittest.main()
