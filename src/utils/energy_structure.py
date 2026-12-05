"""从同一套坐标生成 FoldX 输入，并记录可回溯到原始残基的编号映射。"""

import csv
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase, digits

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.PDB.Chain import Chain
from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Model import Model
from Bio.PDB.PDBExceptions import PDBConstructionException

from src.utils.struct_chains import _protein_chain


_TOOL_CHAINS = ascii_uppercase + ascii_lowercase + digits
_BACKBONE = {"N", "CA", "C", "O"}
_MAP_FIELDS = (
    "author_chain", "author_number", "insertion_code", "ref_pos",
    "tool_chain", "tool_number", "wt", "complete_backbone", "missing_input_atoms",
)


def missing_heavy_atoms(aa, atoms):
    """列出标准残基在实验坐标或 FoldX 模型中缺失的重原子。

    Args:
        aa: 氨基酸的单字母代码。
        atoms: 坐标中已有的原子名称。

    Returns:
        按名称排序的缺失重原子列表。
    """
    required = _BACKBONE.union(residue_atom_bond_state.get(aa, ()))
    if aa != "G":
        required.add("CB")
    return sorted(required.difference(atoms))


def _source_notes(path, is_cif):
    """提取结构文件中的构建体注释和显式链终止记录。

    Args:
        path: 源结构文件路径。
        is_cif: 源文件是否为 mmCIF 格式。

    Returns:
        注释和链终止位置的二元组。PDB 注释保留为原始行，终止位置用
        作者链名、残基编号和插入码表示。mmCIF 注释按字段保存，终止位置集为空。
    """
    if is_cif:
        data = MMCIF2Dict(path)
        notes = {key: values for key, values in data.items()
                 if key in {"_entity.pdbx_mutation", "_entity.pdbx_description"}
                 or key.startswith(("_struct_ref_seq_dif.", "_pdbx_struct_mod_residue."))}
        return notes, set()
    notes, ends = [], set()
    previous = None
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("COMPND", "SEQADV", "MODRES", "EXPDTA", "DBREF", "TITLE ")):
                notes.append(line.rstrip())
            elif line.startswith("ATOM  "):
                previous = (line[21:22], int(line[22:26]), line[26:27].strip())
            elif line.startswith("TER") and previous is not None:
                ends.add(previous)
    return notes, ends


def _tool_numbers(residues, author_chain, ends):
    """为插入残基分配唯一工具编号，在肽链断点处保留编号间隔。

    Args:
        residues: 按结构顺序排列的非空残基序列。
        author_chain: 这些残基所属的作者链名。
        ends: 源文件显式标记为链末端的作者链名、编号和插入码三元组集合。

    Returns:
        与输入逐项对应的工具编号列表，以及编号不连续处前后两个残基的原始标识。
    """
    steps, breaks = [], []
    for prev, curr in pairwise(residues):
        before = [prev.id[1], prev.id[2].strip()]
        after = [curr.id[1], curr.id[2].strip()]
        broken = ((author_chain, *before) in ends or "C" not in prev or "N" not in curr
                  or prev["C"] - curr["N"] >= 1.8)
        step = max(after[0] - before[0], 2 if broken else 1)
        steps.append(step)
        if step > 1:
            breaks.append({"before": before, "after": after})
    numbers = list(accumulate(steps, initial=max(1, residues[0].id[1])))
    if numbers[-1] > 9999:  # Compact long mmCIF author numbers for PDB output.
        numbers = list(accumulate((min(s, 2) for s in steps), initial=1))
    return numbers, breaks


def prepare_structure(
    pdb_path: Path | None, mapping_path: Path | None, group_a: tuple[str, ...],
    group_b: tuple[str, ...], folder: Path,
):
    """从装配体的首个模型生成残基映射和修复前的 FoldX 输入。

    有参考位点成功映射时，输出 A 组首链的坐标；若指定了 B 组且两组链均
    完整，再输出两组链的复合物坐标。映射表也保留未匹配的参考位点。

    Args:
        pdb_path: 原始 PDB 或 mmCIF 装配体路径，可为 None。
        mapping_path: 含参考位点、结构编号及插入码的 CSV 路径，可为 None。
        group_a: A 组的作者链名，首链用于与参考序列对齐。
        group_b: B 组的作者链名；空元组表示没有伙伴组。
        folder: 本次运行的输出目录，用于保存映射表及各分支的 input.pdb。

    Returns:
        已映射参考位点到残基记录的字典、两组工具链名字符串以及结构元数据。
        源结构缺失或无法解析时前两项分别为空字典和两个空字符串。
    """
    if pdb_path is None:
        return {}, ("", ""), {"source_structure": None}
    is_cif = pdb_path.suffix.lower() in {".cif", ".mmcif"}
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    try:
        model = next(parser.get_structure("wt", pdb_path).get_models())
        notes, ends = _source_notes(pdb_path, is_cif)
    except (OSError, ValueError, KeyError, StopIteration, PDBConstructionException):
        return {}, ("", ""), {"source_structure": str(pdb_path)}

    chain_ids = dict(zip(group_a + group_b, _TOOL_CHAINS))
    groups = tuple("".join(chain_ids[ch] for ch in group) for group in (group_a, group_b))
    removed = [{"author_chain": ch.id, "author_number": res.id[1],
                "insertion_code": res.id[2].strip(), "name": res.resname}
               for ch in model for res in ch
               if res.id[0] != " " or res.resname not in protein_letters_3to1]
    context = {
        "source_structure": str(pdb_path.resolve()),
        "structure_sha256": sha256(pdb_path.read_bytes()).hexdigest(),
        "model": model.serial_num, "group_a": list(group_a), "group_b": list(group_b),
        "author_to_tool_chain": chain_ids, "excluded_chains": [
            ch.id for ch in model if ch.id not in chain_ids],
        "removed_residues": removed, "construct_annotations": notes,
        "chain_coverage": {}, "backbone_breaks": {}, "residue_mapping": "residue_mapping.csv",
    }
    folder.mkdir(parents=True, exist_ok=True)
    rows, selected = [], {}
    for source, tool_id in chain_ids.items():
        chain = _protein_chain(model, source, tool_id)
        if not chain:
            continue
        residues = list(chain)
        numbers, breaks = _tool_numbers(residues, source, ends)
        context["backbone_breaks"][source] = breaks
        context["chain_coverage"][source] = len(chain)
        selected[source] = Chain(tool_id)
        for residue, number in zip(residues, numbers):
            _, author_number, insertion = residue.id
            aa = protein_letters_3to1[residue.resname]
            row = {"author_chain": source, "author_number": author_number,
                   "insertion_code": insertion.strip(), "tool_chain": tool_id,
                   "tool_number": number, "wt": aa,
                   "complete_backbone": _BACKBONE.issubset(residue.child_dict),
                   "missing_input_atoms": " ".join(missing_heavy_atoms(aa, residue.child_dict))}
            rows.append(row)
            chain.detach_child(residue.id)
            residue.id = (" ", number, " ")
            selected[source].add(residue)

    sites = {}
    if mapping_path is not None and mapping_path.is_file():
        target = {(r["author_number"], r["insertion_code"]): r for r in rows
                  if r["author_chain"] == group_a[0]}
        with mapping_path.open(newline="", encoding="utf-8") as handle:
            for entry in csv.DictReader(handle):
                position = entry.get("ref_pos")
                number = entry.get("struct_resnum")
                insertion = (entry.get("insertion_code") or "").strip()
                try:
                    pos = int(position)
                    row = target[int(number), insertion]
                except (KeyError, TypeError, ValueError):
                    rows.append({"author_chain": group_a[0], "author_number": number,
                                 "insertion_code": insertion, "ref_pos": position})
                    continue
                row["ref_pos"] = pos
                sites[pos] = row
    with (folder / context["residue_mapping"]).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_MAP_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    if not sites:
        return sites, groups, context

    branches = {"A": group_a[:1]}
    if group_b and selected.keys() == chain_ids.keys():
        branches["AB"] = group_a + group_b
    writer = PDBIO()
    for branch, chains in branches.items():
        structure = Model(0)
        for source in chains:
            structure.add(selected[source])
        directory = folder / branch
        directory.mkdir(exist_ok=True)
        writer.set_structure(structure)
        writer.save(str(directory / "input.pdb"))
    return sites, groups, context
