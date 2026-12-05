"""从选定的蛋白质坐标计算残基可及表面积和 DSSP 二级结构。"""

from io import StringIO
import os
from pathlib import Path
import subprocess

from Bio.PDB import MMCIFIO
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


_TOOLS = Path(__file__).resolve().parents[2] / "tools"


def write_cif_inputs(
    folder: Path, target: Chain, partner: Chain,
) -> dict[tuple[int, str], tuple[int, str]]:
    """写出 A.cif 和含伙伴链时的 AB.cif，并保留目标链的编号映射。

    按链重新分配连续残基编号，以适配 FreeSASA 2.1.2 对作者链名和长编号的
    限制。以字符串写入坐标以保留精度，复合物沿用 A.cif 中全部目标链原子。

    Args:
        folder: 存放 mmCIF 输入文件的目录。
        target: 已筛选重原子的目标链 A。
        partner: 已筛选重原子的伙伴链 B，可为空链。

    Returns:
        目标链原始残基标识到临时标识的映射。键和值均由编号和插入码组成，
        临时编号从 1 开始，临时插入码为空字符串。
    """
    atom_fields = ("id", "type_symbol", "label_atom_id", "label_comp_id",
                   "label_asym_id", "label_entity_id", "label_seq_id",
                   "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv")
    atoms = {field: [] for field in atom_fields}
    data = {"data_": "wt", "_entry.id": ["wt"]}
    ids = {}
    writer = MMCIFIO()
    for entity, chain in enumerate((target, partner), 1):
        if not chain:
            continue
        chain_id = chain.id
        for position, residue in enumerate(chain, 1):
            if entity == 1:
                ids[residue.id[1], residue.id[2].strip()] = (position, "")
            for atom in residue:
                values = (len(atoms["id"]) + 1, atom.element, atom.name, residue.resname,
                          chain_id, entity, position, *atom.coord, atom.occupancy, atom.bfactor)
                for field, value in zip(atom_fields, values):
                    atoms[field].append(str(value))
        data.update({"_atom_site." + key: values for key, values in atoms.items()})
        for name in ("atom_id", "comp_id", "seq_id", "asym_id"):
            data["_atom_site.auth_" + name] = atoms["label_" + name]
        for field, value in (("group_PDB", "ATOM"), ("label_alt_id", "."),
                             ("pdbx_PDB_ins_code", "?"), ("pdbx_PDB_model_num", "1")):
            data["_atom_site." + field] = [value] * len(atoms["id"])
        for key, value in (("_entity.id", str(entity)), ("_entity.type", "polymer"),
                           ("_struct_asym.id", chain_id), ("_struct_asym.entity_id", str(entity))):
            data.setdefault(key, []).append(value)
        writer.set_dict(data)
        writer.save(str(folder / ("A.cif" if entity == 1 else "AB.cif")))
    return ids


def residue_asa(cif_path: Path, chain_id: str) -> dict[tuple[int, str], float]:
    """用固定的 FreeSASA 参数计算指定链各残基的总溶剂可及表面积。

    Args:
        cif_path: 含所有参与表面积计算的链、采用临时编号的 mmCIF 输入路径。
        chain_id: 要从结果中提取的链名。

    Returns:
        从临时残基标识（编号、空插入码）到绝对面积的字典。RSA 输出的面积
        单位为 Å²，保留两位小数。

    Raises:
        FileNotFoundError: 找不到 FreeSASA 可执行文件。
        subprocess.CalledProcessError: FreeSASA 执行失败。
        ValueError: RSA 输出未包含预期的 FreeSASA 2.1.2 标识，或数值字段无效。
    """
    bundled = _TOOLS / "freesasa" / "bin" / "freesasa.exe"
    executable = bundled if os.name == "nt" and bundled.is_file() else "freesasa"
    output = subprocess.run(
        [executable, "--lee-richards", "--probe-radius=1.4", "--resolution=20",
         "--radii=protor", "--format=rsa", "--cif", cif_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout
    lines = output.splitlines()
    if "REM  FreeSASA 2.1.2" not in lines:
        raise ValueError("Expected RSA output from FreeSASA 2.1.2")
    # mmCIF author numbers are unpadded; our temporary IDs have no insertion.
    areas = {}
    for line in lines:
        if line.startswith("RES ") and line[8] == chain_id:
            number, area, *_ = line[9:].split()
            areas[int(number), ""] = float(area)
    return areas


def _secondary_structure(code: str) -> str:
    """将 DSSP 代码归并为三类二级结构。

    Args:
        code: DSSP 单字符二级结构代码。

    Returns:
        H、G、I 对应 helix，E、B 对应 strand，其余代码对应 coil。
    """
    if code in {"H", "G", "I"}:
        return "helix"
    if code in {"E", "B"}:
        return "strand"
    return "coil"


def residue_dssp(cif_path: Path, chain_id: str) -> dict[tuple[int, str], str]:
    """用 DSSP 4.6.1 为单独的目标链分配三类二级结构。

    Args:
        cif_path: 含目标链坐标和临时残基编号的 mmCIF 路径。
        chain_id: 需要返回二级结构的链名。

    Returns:
        临时残基标识（编号、空插入码）到 helix、strand 或 coil 的映射。
        DSSP 标记为问号的残基不进入映射。

    Raises:
        FileNotFoundError: 找不到 mkdssp 可执行文件。
        subprocess.CalledProcessError: mkdssp 执行失败。
        ValueError: 输出缺少预期的 DSSP 4.6.1 版本，或残基编号无法解析。
    """
    chemistry = _TOOLS / "chemistry"
    bundled = chemistry / "Library" / "bin" / "mkdssp.exe"
    executable = "mkdssp"
    env = None
    if os.name == "nt" and bundled.is_file():
        executable = str(bundled)
        env = {**os.environ, "LIBCIFPP_DATA_DIR": str(chemistry / "share" / "libcifpp")}

    output = subprocess.run(
        [executable, "--output-format=mmcif", cif_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        check=True, env=env,
    ).stdout
    result = MMCIF2Dict(StringIO(output))
    versions = dict(zip(result.get("_software.name", []), result.get("_software.version", [])))
    if versions.get("DSSP") != "4.6.1":
        raise ValueError("Expected mmCIF output from mkdssp 4.6.1")
    rows = zip(
        result.get("_dssp_struct_summary.label_asym_id", []),
        result.get("_dssp_struct_summary.label_seq_id", []),
        result.get("_dssp_struct_summary.secondary_structure", []),
    )
    return {
        (int(number), ""): _secondary_structure(code)
        for chain, number, code in rows if chain == chain_id and code != "?"
    }
