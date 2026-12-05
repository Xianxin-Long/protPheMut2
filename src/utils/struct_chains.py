"""为结构特征计算选取已观测到的蛋白质重原子。"""

from collections import defaultdict
import csv
from pathlib import Path

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
import numpy as np

from scripts.residue_mapping import read_fasta_1


def mapped_residues(path: str | Path, target: Chain) -> dict[int, Residue]:
    """Map reference positions to observed residues by author number and insertion code.

    Args:
        path: Mapping CSV produced by residue_mapping.py.
        target: Target chain with the original author residue numbers.

    Returns:
        Observed target-chain residues keyed by one-based reference position.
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


def read_optional_reference(path: str | Path | None) -> str | None:
    """读取用于校验结构野生型的可选参考序列。

    Args:
        path: 参考 FASTA 路径，省略时不使用参考序列校验。

    Returns:
        第一条参考序列。未指定路径时返回 None；指定文件不可读或没有有效记录
        时返回空字符串，使需要该参考序列的位点保持缺失。
    """
    if path is None:
        return None
    try:
        return read_fasta_1(path)
    except (OSError, StopIteration, ValueError):
        return ""


def _conformers(residue):
    """枚举标准残基的各个替代构象及其可用重原子。

    Args:
        residue: Biopython 残基对象，可包含无序的残基类型或原子位置。

    Yields:
        排序键、残基变体及原子名字典。排序键依次为负平均占有率、交替位置
        标识和残基名。字典合并该构象专有的重原子和各构象共享的重原子。
    """
    variants = residue.disordered_get_list() if residue.is_disordered() == 2 else [residue]
    for variant in variants:
        if variant.id[0] != " " or variant.resname not in protein_letters_3to1:
            continue
        groups = defaultdict(dict)
        for atom in variant.get_unpacked_list():
            if atom.element not in {"H", "D", "T"} and atom.occupancy != 0:
                groups[atom.altloc][atom.id] = atom
        shared = groups.pop(" ", {})
        for altloc, atoms in (groups or {" ": shared}).items():
            if atoms:
                occupancy = sum(a.occupancy for a in atoms.values()) / len(atoms)
                yield (-occupancy, altloc, variant.resname), variant, shared | atoms


def _protein_chain(model: Model, source_id: str | None, output_id: str) -> Chain:
    """复制目标链的标准残基，为每个残基选择一个重原子构象。

    Args:
        model: 待提取链的结构模型。
        source_id: 原始作者链名，为 None 或不存在时返回空链。
        output_id: 新链使用的链名。

    Returns:
        保留原始残基编号和插入码的链。每个残基采用平均占有率最高的构象，
        并列时依次按交替位置标识和残基名字典序选择。
    """
    chain = Chain(output_id)
    if source_id not in model:
        return chain
    for residue in model[source_id]:
        chosen = min(_conformers(residue), key=lambda item: item[0], default=None)
        if chosen is None:
            continue
        _, variant, atoms = chosen
        observed = Residue(variant.id, variant.resname, variant.segid)
        for atom in atoms.values():
            atom = atom.copy()
            atom.set_altloc(" ")
            atom.disordered_flag = 0
            observed.add(atom)
        chain.add(observed)
    return chain


def read_chains(path: Path, chain_a: str, chain_b: str | None) -> tuple[Chain, Chain]:
    """从给定 PDB 或 mmCIF 装配体的首个模型中读取目标链和伙伴链。

    Args:
        path: 已选装配体的结构文件路径。
        chain_a: 目标链的作者链名。
        chain_b: 伙伴链的作者链名，可为 None。

    Returns:
        依次命名为 A 和 B 的目标链与伙伴链，重原子坐标保留输入文件精度。
        未找到的链以空链表示。
    """
    is_cif = path.suffix.lower() in {".cif", ".mmcif"}
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    model = next(parser.get_structure("wt", path).get_models())
    target, partner = _protein_chain(model, chain_a, "A"), _protein_chain(model, chain_b, "B")
    # Biopython parses coordinates as float32. Recover the file precision
    # before applying the inclusive contact threshold or exporting to tools.
    if is_cif:
        cif = MMCIF2Dict(path)
        coordinates = np.array([cif[f"_atom_site.Cartn_{axis}"] for axis in "xyz"], dtype=float).T
        by_atom = dict(zip(cif["_atom_site.id"], coordinates))
    for chain in (target, partner):
        for atom in chain.get_atoms():
            if is_cif:
                atom.set_coord(by_atom[str(atom.serial_number)])
            else:
                atom.set_coord(np.round(atom.coord.astype(float), 3))
    return target, partner
