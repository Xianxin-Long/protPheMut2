"""Regression checks for structural features in reference-sequence coordinates."""

import os
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from src.feature_calc import calc_struct_feat as struct
from src.utils.struct_surface import residue_dssp


_ROOT = Path(__file__).resolve().parents[1]


def atom_records(path):
    """按文件顺序读取 mmCIF 原子的标识、元素和坐标字段。

    Args:
        path: 待检查的 mmCIF 路径。

    Returns:
        每个原子对应一个字段元组，字段值沿用 mmCIF 中的字符串。
    """
    cif = MMCIF2Dict(path)
    fields = ("auth_asym_id", "auth_seq_id", "label_comp_id", "label_atom_id",
              "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z")
    return list(zip(*(cif["_atom_site." + field] for field in fields), strict=True))


class DsspStateTests(unittest.TestCase):
    """覆盖 DSSP 状态分组及链筛选。"""

    def test_grouping_distinguishes_coil_from_absent_residue(self):
        """检查 coil 与二级结构缺失的残基可区分。"""
        states = "HGIEBPTS."
        output = (
            "data_dssp\n_software.name DSSP\n_software.version 4.6.1\n"
            "loop_\n_dssp_struct_summary.label_asym_id\n_dssp_struct_summary.label_seq_id\n"
            "_dssp_struct_summary.secondary_structure\n"
            + "\n".join(f"A {i} {state}" for i, state in enumerate(states, start=1))
            + "\nB 10 H\nA 11 ?\n"
        )
        with patch("src.utils.struct_surface.subprocess.run", return_value=CompletedProcess(
            [], 0, stdout=output,
        )):
            assignments = residue_dssp(Path("isolated.cif"), "A")
        expected = ["helix"] * 3 + ["strand"] * 2 + ["coil"] * 4
        self.assertEqual(assignments, {(i, ""): value for i, value in enumerate(expected, start=1)})
        self.assertNotIn((10, ""), assignments)


class StructEncoderTests(unittest.TestCase):
    """用坐标和映射已知的结构检查突变编码。"""

    def setUp(self):
        """为每项测试建立含插入码、链间接触和未映射位点的临时结构。"""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.structure = root / "structure.pdb"
        self.mapping = root / "mapping.csv"
        self.variants = root / "mutations.txt"

        # X:10 and X:10A are distinct. X:80 is a sequence neighbor of X:10A
        # despite its author number; X:81 is three reference positions away.
        self.mapping.write_text(
            "ref_pos,struct_resnum,insertion_code\n"
            "2,,\n4,10,\n5,10,A\n7,80,\n8,81,\n20,82,\n"
        )
        residues = [
            ("X", 10, " ", "GLY", 3.0), ("X", 10, "A", "ALA", 0.0),
            ("X", 80, " ", "GLY", 4.0), ("X", 81, " ", "GLY", -5.0),
            ("X", 82, " ", "GLY", 35.0),
            ("Y", 10, " ", "GLY", 5.0), ("Y", 11, " ", "GLY", 9.0),
            ("Z", 10, " ", "GLY", 0.2),
        ]
        atoms = []
        for chain, number, insertion, residue, x in residues:
            coords = [
                ("N", x, 0, 0), ("CA", x, 1, 0),
                ("C", x, 2, 0), ("O", x, 3, 0),
            ]
            if residue == "ALA":
                coords.append(("CB", x, 1, 1))
            if (chain, number) == ("Y", 11):
                coords.append(("H", 0.1, 2, 0))
            for name, x_atom, y_atom, z_atom in coords:
                atoms.append(
                    f"ATOM  {len(atoms) + 1:5d} {name:4s} {residue} {chain}"
                    f"{number:4d}{insertion}   "
                    f"{x_atom:8.3f}{y_atom:8.3f}{z_atom:8.3f}"
                    f"  1.00 20.00          {name[0]:>2s}\n"
                )
        self.structure.write_text("".join(atoms) + "END\n")

    def encode(self, mutations, *, target="X", partner=None, **settings):
        """使用当前测试结构计算指定突变的特征。

        Args:
            mutations: 按输入顺序排列的突变字符串。
            target: 携带突变的作者链名。
            partner: 伙伴链名，可为 None。
            **settings: 传给 StructEncoder 的其他构造参数。

        Returns:
            已完成特征计算的编码器。
        """
        self.variants.write_text("".join(f"target {v}\n" for v in mutations))
        encoder = struct.StructEncoder(
            self.variants, self.structure, self.mapping, chain_a=target, chain_b=partner, **settings,
        )
        encoder.encode()
        return encoder

    def test_complex_uses_identical_target_atoms_and_reference_contacts(self):
        """核查两次表面积计算的目标原子相同，并按参考位置计数接触。"""
        coordinates = {}

        def residue_asa(path, chain_id):
            """记录目标链原子，模拟两种链环境的残基面积。

            Args:
                path: 单链或双链 mmCIF 路径。
                chain_id: 要记录的目标链名。

            Returns:
                两个测试残基的固定面积映射。
            """
            atoms = atom_records(path)
            chain_count = len({atom[0] for atom in atoms})
            coordinates[chain_count] = [atom for atom in atoms if atom[0] == chain_id]
            area = 64.5 if chain_count == 1 else 49.0
            return {(2, ""): area, (5, ""): 70.0}

        def residue_dssp(path, chain_id):
            """检查 DSSP 输入仅含目标链，并返回预设分组。

            Args:
                path: 单链 mmCIF 路径。
                chain_id: 预期的目标链名。

            Returns:
                两个测试残基的二级结构映射。
            """
            self.assertEqual({atom[0] for atom in atom_records(path)}, {chain_id})
            return {(2, ""): "helix", (5, ""): "strand"}

        variants = ["A5V", "G20A", "A5G"]
        with patch.object(struct, "residue_asa", side_effect=residue_asa), patch.object(
            struct, "residue_dssp", side_effect=residue_dssp,
        ):
            encoder = self.encode(variants, partner="Y")

        self.assertEqual(set(coordinates), {1, 2})
        self.assertTrue(coordinates[1])
        self.assertEqual(coordinates[1], coordinates[2])
        self.assertEqual([r["mutation"] for r in encoder.mutations], variants)
        for record in (encoder.mutations[0], encoder.mutations[2]):
            self.assertAlmostEqual(record["S01"], 0.5)  # Wilke maximum for Ala is 129 Å².
            self.assertEqual(record["S02"], "helix")
            self.assertEqual(record["S03"], 1)
            self.assertAlmostEqual(record["S04"], 15.5)
            self.assertAlmostEqual(record["S05"], 5.0)
            self.assertEqual(record["S06"], 1)
        distal = encoder.mutations[1]
        self.assertAlmostEqual(distal["S01"], 70.0 / 104.0)  # Wilke maximum for Gly.
        self.assertEqual(distal["S02"], "strand")
        self.assertEqual(distal["S03"], 0)
        self.assertEqual(distal["S04"], 0.0)
        self.assertAlmostEqual(distal["S05"], 26.0)
        self.assertEqual(distal["S06"], 0)

    def test_mmcif_preserves_author_ids_and_submillangstrom_distance(self):
        """验证多字符作者链名、残基插入码和 5 Å 边界附近的坐标精度。"""
        from Bio.PDB import MMCIFIO, PDBParser

        model = PDBParser(QUIET=True).get_structure("complex", self.structure)
        model[0]["X"].id = "kinase"
        model[0]["Y"].id = "regulator"
        writer = MMCIFIO()
        writer.set_structure(model)
        self.structure = self.structure.with_suffix(".cif")
        writer.save(str(self.structure))
        cif = MMCIF2Dict(self.structure)
        for i, number in enumerate(cif["_atom_site.auth_seq_id"]):
            if cif["_atom_site.auth_asym_id"][i] == "regulator" and number == "10":
                cif["_atom_site.Cartn_x"][i] = "5.0004"
        writer.set_dict(cif)
        writer.save(str(self.structure))
        # The second observed target residue, author 10A, has tool-local ID 2.
        with patch.object(struct, "residue_asa", return_value={(2, ""): 64.5}), patch.object(
            struct, "residue_dssp", return_value={(2, ""): "helix"},
        ):
            encoder = self.encode(["A5V"], target="kinase", partner="regulator")
        record = encoder.mutations[0]
        self.assertEqual((record["S01"], record["S02"], record["S04"]), (0.5, "helix", 0.0))
        self.assertEqual((record["S03"], record["S06"]), (1, 0))
        self.assertAlmostEqual(record["S05"], 5.0004, places=5)

    def test_monomer_missing_partner_unmapped_and_mismatched_wt(self):
        """核查单体、未映射位置及野生型不符时各列的缺失范围。"""
        with patch.object(struct, "residue_asa", return_value={(2, ""): 129.0}), patch.object(
            struct, "residue_dssp", return_value={(2, ""): "coil"},
        ):
            for partner in (None, "X"):
                with self.subTest(partner=partner):
                    encoder = self.encode(["A5V", "A2G", "G5R"], partner=partner)
                    observed = encoder.mutations[0]
                    self.assertEqual((observed["S01"], observed["S02"], observed["S03"]), (1.0, "coil", 1))
                    self.assertTrue(all(np.isnan(observed[key]) for key in ("S04", "S05", "S06")))
                    for record in encoder.mutations[1:]:
                        self.assertTrue(all(np.isnan(record[f"S0{i}"]) for i in range(1, 7)))

    def test_backend_failure_only_affects_dependent_features(self):
        """验证后端失败后仍保留可独立计算的特征。"""

        def residue_asa(path, chain_id):
            """模拟单链面积可用但双链面积计算失败的情况。

            Args:
                path: 工具输入的 mmCIF 路径。
                chain_id: 目标链名。

            Returns:
                单链测试残基的面积映射。

            Raises:
                OSError: 输入结构还包含其他链。
            """
            if any(atom[0] != chain_id for atom in atom_records(path)):
                raise OSError("FreeSASA unavailable for complex")
            return {(2, ""): 129.0}

        with patch.object(struct, "residue_asa", side_effect=residue_asa), patch.object(
            struct, "residue_dssp", side_effect=OSError("DSSP unavailable"),
        ):
            encoder = self.encode(["A5V"], partner="Y")
        record = encoder.mutations[0]
        self.assertTrue(np.isnan(record["S02"]))
        self.assertTrue(np.isnan(record["S04"]))
        self.assertEqual((record["S01"], record["S03"], record["S05"], record["S06"]), (1, 1, 5, 1))
        self.assertNotIn("qc", vars(encoder))
        self.assertNotIn("tool_errors", vars(encoder))

    def test_missing_isolated_area_leaves_both_area_features_nan(self):
        """验证缺少单链面积时相对暴露度和埋藏面积均为 NaN。"""
        with patch.object(struct, "residue_asa", side_effect=[OSError(), {(2, ""): 49.0}]), patch.object(
            struct, "residue_dssp", return_value={(2, ""): "strand"},
        ):
            record = self.encode(["A5V"], partner="Y").mutations[0]
        self.assertTrue(np.isnan(record["S01"]) and np.isnan(record["S04"]))
        self.assertEqual((record["S02"], record["S03"], record["S05"], record["S06"]), ("strand", 1, 5, 1))

    def test_quality_masks_preserve_neighbor_geometry(self):
        """验证低置信位点仍以邻居身份参与其余位点的几何计算。"""
        with patch.object(struct, "residue_asa", return_value={(2, ""): 64.5}), patch.object(
            struct, "residue_dssp", return_value={(2, ""): "helix"},
        ):
            encoder = self.encode(
                ["A5V", "G8V"], partner="Y", low_confidence_sites={8}, interface_reliable=False,
            )
        # The masked neighbor remains part of the fixed WT construct.
        observed, masked = encoder.mutations
        self.assertEqual((observed["S01"], observed["S02"], observed["S03"]), (0.5, "helix", 1))
        self.assertTrue(all(np.isnan(observed[key]) for key in ("S04", "S05", "S06")))
        self.assertTrue(all(np.isnan(masked[f"S0{i}"]) for i in range(1, 7)))

    def test_reference_or_observed_wt_mismatch_gives_missing_features(self):
        """核查突变与参考或结构残基不一致时的 NaN。"""
        reference = self.variants.with_suffix(".fasta")
        reference.write_text(">target\nGGGGSGGG\n")
        with patch.object(struct, "residue_asa") as asa, patch.object(struct, "residue_dssp") as dssp:
            for fasta, variants in ((reference, ["A5V", "S5V"]), (None, ["G5V"])):
                with self.subTest(fasta=fasta):
                    encoder = self.encode(variants, reference_fasta=fasta)
                    for record in encoder.mutations:
                        self.assertTrue(all(np.isnan(record[f"S0{i}"]) for i in range(1, 7)))
        asa.assert_not_called()
        dssp.assert_not_called()

    def test_absent_structure_or_mapping_keeps_input_records(self):
        """验证结构或映射文件缺失时仍按输入顺序保留每条突变。"""
        self.variants.write_text("target A5V\ntarget A5G\n")
        missing_map = self.mapping.with_name("absent.csv")
        with patch.object(struct, "residue_asa") as asa, patch.object(struct, "residue_dssp") as dssp:
            for pdb, mapping in ((None, None), (self.structure, None), (self.structure, missing_map)):
                with self.subTest(pdb=pdb, mapping=mapping):
                    encoder = struct.StructEncoder(self.variants, pdb, mapping, chain_a="X")
                    encoder.encode()
                    self.assertEqual([r["mutation"] for r in encoder.mutations], ["A5V", "A5G"])
                    for record in encoder.mutations:
                        self.assertTrue(all(np.isnan(record[f"S0{i}"]) for i in range(1, 7)))
        asa.assert_not_called()
        dssp.assert_not_called()

    def test_unavailable_requested_reference_and_empty_model_preserve_rows(self):
        """提供的参考数据不可用时，保留每行并将依赖结构的特征置为 NaN。"""
        reference = self.variants.with_suffix(".fasta")
        for state in ("missing_fasta", "empty_fasta", "empty_model"):
            with self.subTest(state=state):
                if state == "empty_fasta":
                    reference.write_text("")
                if state == "empty_model":
                    self.structure.write_text("END\n")
                encoder = self.encode(["A5V", "A5G"], reference_fasta=None if state == "empty_model" else reference)
                self.assertEqual([row["mutation"] for row in encoder.mutations], ["A5V", "A5G"])
                for row in encoder.mutations:
                    self.assertTrue(all(np.isnan(row[f"S0{i}"]) for i in range(1, 7)))

    def test_invalid_mapping_row_only_masks_affected_residue(self):
        """缺失、无法解析或找不到的映射仅影响当前参考位点。"""
        original = self.mapping.read_text()
        with patch.object(struct, "residue_asa", return_value={(2, ""): 129.0}), patch.object(
            struct, "residue_dssp", return_value={(2, ""): "helix"},
        ):
            for row in ("8,unknown,", "unknown,81,", "8,9999,", "8"):
                with self.subTest(row=row):
                    self.mapping.write_text(original.replace("8,81,", row))
                    observed, unmapped = self.encode(["A5V", "G8V"]).mutations
                    self.assertEqual((observed["S01"], observed["S02"]), (1, "helix"))
                    self.assertTrue(all(np.isnan(unmapped[f"S0{i}"]) for i in range(1, 7)))


class ExperimentalStructureTests(unittest.TestCase):
    """使用实验结构和本机后端核对已知位点的结构特征。"""

    @unittest.skipUnless(
        os.name == "nt" and (_ROOT / "tools/freesasa/bin/freesasa.exe").is_file()
        and (_ROOT / "tools/chemistry/Library/bin/mkdssp.exe").is_file(),
        "requires the bundled FreeSASA 2.1.2 and mkdssp 4.6.1",
    )
    def test_7myn_interface_noncontact_and_unmapped_variants(self):
        """逐项检查 7MYN 的链间接触、无接触及缺失坐标位点。"""
        data = _ROOT / "data/7MYN"
        selected = {"I31L", "I13V", "K240T"}
        lines = (data / "PI3KA_mutations.txt").read_text().splitlines()
        with TemporaryDirectory() as folder:
            variants = Path(folder) / "mutations.txt"
            variants.write_text("\n".join(s for s in lines if s.split()[1] in selected) + "\n")
            encoder = struct.StructEncoder(
                variants, data / "7MYN_assembly1.pdb", data / "7MYN_mapping.csv",
                reference_fasta=data / "7MYN.fasta", chain_b="B",
            )
            encoder.encode()
        records = {r["mutation"]: r for r in encoder.mutations}
        self.assertEqual(set(records), selected)
        # Independent FreeSASA A and AB runs, isolated DSSP and direct
        # enumeration of heavy-atom distances in the original assembly.
        for variant, asa, contacts, burial, distance, partners in [
            ("I31L", 100.68, 4, 90.02, 3.286455, 4),
            ("I13V", 70.60, 6, 0.00, 9.364723, 0),
        ]:
            with self.subTest(variant=variant):
                record = records[variant]
                self.assertAlmostEqual(record["S01"], asa / 197.0, delta=0.01 / 197.0)
                self.assertEqual((record["S02"], record["S03"]), ("strand", contacts))
                self.assertAlmostEqual(record["S04"], burial, delta=0.01)
                self.assertAlmostEqual(record["S05"], distance, delta=1e-5)
                self.assertEqual(record["S06"], partners)
        self.assertTrue(all(np.isnan(records["K240T"][f"S0{i}"]) for i in range(1, 7)))
