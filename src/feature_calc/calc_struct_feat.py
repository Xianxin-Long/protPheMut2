"""Encode S01–S06 on the observed coordinates of one WT structure."""

from collections.abc import Collection
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from Bio.Data.PDBData import protein_letters_3to1, residue_sasa_scales
from Bio.PDB.Chain import Chain
from Bio.PDB.PDBExceptions import PDBException
from Bio.PDB.Residue import Residue
import numpy as np

from src.utils.mutations import read_mutations
from src.utils.struct_chains import read_chains, read_optional_reference
from src.utils.struct_geometry import contact_features
from src.utils.struct_surface import residue_asa, residue_dssp, write_cif_inputs


_FEATURES = ("S01", "S02", "S03", "S04", "S05", "S06")
# Tien et al. (2013), theoretical maxima in Å², called Wilke by Biopython.
_MAX_ASA = residue_sasa_scales["Wilke"]


def _mapped_residues(path: str | Path, target: Chain) -> dict[int, Residue]:
    """按作者残基编号和插入码，将参考位点与目标链的观测残基关联。

    Args:
        path: residue_mapping.py 生成的映射 CSV 路径。
        target: 保留作者残基编号的目标链。

    Returns:
        从 1 开始的参考位置到链中实际观测残基的映射。
    """
    mapped = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                number = int(row["struct_resnum"])
                insertion = (row["insertion_code"] or "").strip() or " "
                mapped[int(row["ref_pos"])] = target[" ", number, insertion]
            except (KeyError, ValueError, TypeError):
                continue
    return mapped


def _run_surface(tool, path):
    """在指定结构上运行表面积或二级结构工具，提取 A 链的结果。

    Args:
        tool: 接受结构路径和链标识的残基级计算函数。
        path: 单链或复合物的临时 mmCIF 文件路径。

    Returns:
        以临时残基标识为键的计算结果；读写、子进程或解析出错时返回空字典。
    """
    try:
        return tool(path, "A")
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


class StructEncoder:
    """Add S01–S06 in mutation-file order using the first PDB/mmCIF model.

    Supply author chain IDs and the one-based reference-to-author mapping.
    reference_fasta optionally checks WT against the first sequence. Masked
    sites still contribute atoms to their neighbors. Partner features require
    a distinct chain B and a reliable interface.
    """

    def __init__(
        self,
        path: str | Path,
        pdb_path: str | Path | None,
        mapping_path: str | Path | None,
        *,
        chain_a: str = "A",
        chain_b: str | None = None,
        reference_fasta: str | Path | None = None,
        low_confidence_sites: Collection[int] = (),
        interface_reliable: bool = True,
    ) -> None:
        """载入突变记录并设置结构、残基映射和置信度筛选条件。

        Args:
            path: 突变文件路径，每行包含标识符和形如 A42V 的替换。
            pdb_path: 野生型 PDB 或 mmCIF 文件路径，缺失时 S01–S06 均为 NaN。
            mapping_path: 参考位置到作者残基编号与插入码的映射 CSV 路径。
            chain_a: 携带突变的目标链在结构文件中的作者链标识。
            chain_b: 互作链的作者链标识。单体可省略此项。
            reference_fasta: 可选的参考 FASTA，用第一条序列核对野生型残基。
            low_confidence_sites: 跳过特征赋值的参考位点，从 1 开始编号。
            interface_reliable: 是否使用互作链计算 S04–S06。
        """
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        self.chain_a = chain_a
        self.chain_b = chain_b
        self.reference = read_optional_reference(reference_fasta)
        self.low_confidence_sites = set(low_confidence_sites)
        self.interface_reliable = interface_reliable
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        """按文件顺序替换编码器中的突变记录。

        Args:
            path: 每行包含标识符和一个单氨基酸替换的文本文件路径。
        """
        self.mutations = read_mutations(path)

    def _site_features(self):
        """为具有观测坐标且野生型匹配的待编码位点计算结构特征。

        Returns:
            以（参考位置，野生型氨基酸）为键、以 S01–S06 字典为值的映射。
            缺少结构或映射文件以及没有合格位点时返回空字典。
        """
        if self.pdb_path is None or self.mapping_path is None:
            return {}
        chain_b = self.chain_b if self.interface_reliable and self.chain_b != self.chain_a else None
        try:
            target, partner = read_chains(self.pdb_path, self.chain_a, chain_b)
            mapped = _mapped_residues(self.mapping_path, target)
        except (OSError, PDBException, ValueError, KeyError, StopIteration):
            return {}
        requested = {(r["position"], r["wt"]) for r in self.mutations}
        positions = {
            pos: wt for pos, wt in requested
            if pos in mapped and pos not in self.low_confidence_sites
            and protein_letters_3to1[mapped[pos].resname] == wt
            and (self.reference is None or self.reference[pos - 1:pos] == wt)
        }
        if not positions:
            return {}

        geometry = contact_features(mapped, partner, positions.keys())
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            tool_ids = write_cif_inputs(folder, target, partner)
            asa_a = _run_surface(residue_asa, folder / "A.cif")
            dssp = _run_surface(residue_dssp, folder / "A.cif")
            asa_ab = _run_surface(residue_asa, folder / "AB.cif") if partner else {}

        sites = {}
        for position, wt in positions.items():
            residue = mapped[position]
            key = tool_ids[residue.id[1], residue.id[2].strip()]
            intra, distance, cross = geometry[position]
            area = asa_a.get(key, np.nan)
            sites[position, wt] = {
                "S01": area / _MAX_ASA[residue.resname],
                "S02": dssp.get(key, np.nan),
                "S03": intra,
                "S04": area - asa_ab.get(key, np.nan),
                "S05": distance,
                "S06": cross,
            }
        return sites

    def encode(self) -> None:
        """Write S01-S06 in place in input order.

        S01 is isolated A ASA / WT maximum ASA; S02 is isolated A DSSP
        (helix, strand or coil). S03 counts A contacts more than two
        reference positions away. S04 is buried area ASA(A) - ASA(AB) in Å².
        S05 is the shortest distance to B in Å; S06 counts contacting B
        residues. Both contact counts use heavy atoms at or within 5 Å.
        """
        sites = self._site_features()
        missing = dict.fromkeys(_FEATURES, np.nan)
        for record in self.mutations:
            record.update(sites.get((record["position"], record["wt"]), missing))
