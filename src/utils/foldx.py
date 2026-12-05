"""运行 FoldX 5.1，并从同一轮的突变型和野生型结构中提取配对能量。"""

from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
from tempfile import TemporaryDirectory

from Bio.Data.PDBData import protein_letters_3to1

from src.utils.energy_structure import missing_heavy_atoms


_BUNDLED = Path(__file__).resolve().parents[2] / "tools/foldx5/foldx_1_20270131.exe"
_CONDITIONS = ("--temperature=298", "--pH=7", "--ionStrength=0.05", "--water=-IGNORE",
               "--pdbWaters=false", "--pdbIons=false")
_BUILD = ("--numberOfRuns=5", "--moveNeighbours=true", "--out-pdb=true")
_AA = {**protein_letters_3to1, "H1S": "H", "H2S": "H", "H3S": "H"}


def _number(text):
    """解析 FoldX 表格中的有限数值。

    Args:
        text: 分数字段的内容，缺失时可为 None。

    Returns:
        有限浮点数；字段缺失、无法解析或非有限时返回 None。
    """
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _scores(path, column, groups=None):
    """按模型文件名索引 FoldX 表格中指定列的分数。

    Args:
        path: FoldX 输出表路径。
        column: 要读取的能量列名。
        groups: 可选的链组对，按顺序匹配 Group1 和 Group2。

    Returns:
        模型文件名到分数的字典；重复模型名或无效分数对应 None，缺少文件时为空。
    """
    scores = {}
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            header = next((line for line in stream if line.startswith("Pdb\t")), "")
            for row in csv.DictReader(stream, fieldnames=header.rstrip().split("\t"), delimiter="\t"):
                if groups and (row.get("Group1"), row.get("Group2")) != groups:
                    continue
                name = PureWindowsPath(row["Pdb"]).name
                scores[name] = None if name in scores else _number(row.get(column))
    return scores


def _model_hash(path, aa, chain, site, chains):
    """检查模型链组成及指定位点的重原子，并计算文件摘要。

    Args:
        path: FoldX 模型的 PDB 文件路径。
        aa: 目标位点应有的单字母氨基酸代码。
        chain: 目标位点的工具链名。
        site: PDB 残基编号及可选插入码组成的字符串。
        chains: 模型中应出现的全部工具链名集合。

    Returns:
        通过检查的模型文件的 SHA-256 十六进制摘要；文件缺失或检查失败时返回 None。
    """
    if not path.is_file():
        return None
    data = path.read_bytes()
    observed, atoms = set(), set()
    for line in data.decode("ascii", errors="replace").splitlines():
        if line.startswith("ATOM  "):
            observed.add(line[21])
            if line[21] == chain and line[22:27].strip() == site:
                if _AA.get(line[17:20]) != aa or any(_number(line[i:i + 8]) is None for i in (30, 38, 46)):
                    return None
                atoms.add(line[12:16].strip())
    if observed == chains and not missing_heavy_atoms(aa, atoms):
        return sha256(data).hexdigest()
    return None


def _verified_dif(wt, mut, dif):
    """按 FoldX 各字段独立保留六位有效数字的误差核对能量差。

    Args:
        wt: 野生型的 Raw 总能量。
        mut: 突变型的 Raw 总能量。
        dif: FoldX 的 Dif 表中报告的能量差。

    Returns:
        与突变型减野生型一致的 Dif 值；存在缺失分数或超出舍入容差时返回 None。
    """
    if None in (wt, mut, dif):
        return None
    tolerance = sum(0.5 * 10 ** (math.floor(math.log10(abs(x))) - 5) for x in (wt, mut, dif) if x)
    return dif if abs(mut - wt - dif) <= tolerance + 1e-12 else None


def _runs(folder, stem, substitution, binding, groups, recheck=None):
    """逐轮核对 PdbList 中的五对野生型和突变型模型并提取能量差。

    Args:
        folder: 本次突变的模型及分数表所在目录。
        stem: BuildModel 输入 PDB 的文件名主体。
        substitution: 含野生型、链名、位点和突变型的 FoldX 替换字符串。
        binding: 为真时使用两组链的相互作用能，为假时使用总能量。
        groups: 按 Group1、Group2 排列的工具链名字符串对。
        recheck: 可选回调，接收目录和模型文件名对，在总能量核对失败时依次
            重算野生型和突变型能量。

    Returns:
        按运行编号排列的五条记录。可用的配对保存模型摘要、能量及差值来源，
        未取得有效配对差值的记录以 None 表示 delta。

    Raises:
        FileNotFoundError: 缺少 BuildModel 的 PdbList 文件。
    """
    pdb_list = (folder / f"PdbList_{stem}.fxout").read_text().splitlines()
    listed = Counter(PureWindowsPath(name).name for name in pdb_list)
    chains = set("".join(groups) if binding else groups[0])
    if not binding:
        raw = _scores(folder / f"Raw_{stem}.fxout", "total energy")
        dif = _scores(folder / f"Dif_{stem}.fxout", "total energy")

    runs = []
    for run in range(5):
        mut = f"{stem}_1_{run}.pdb"
        wt = "WT_" + mut
        row = {"run": run, "wt": wt, "mut": mut, "delta": None}
        runs.append(row)
        for role, name, aa in (("wt", wt, substitution[0]), ("mut", mut, substitution[-1])):
            if listed[name] == 1:
                row[role + "_sha256"] = _model_hash(folder / name, aa, substitution[1],
                                                    substitution[2:-1], chains)
        if not (row.get("wt_sha256") and row.get("mut_sha256")):
            continue

        if binding:
            source = "AnalyseComplex"
            energies = [_scores(folder / f"Interaction_{Path(name).stem}_AC.fxout",
                                "Interaction Energy", groups).get(name) for name in (wt, mut)]
            delta = energies[1] - energies[0] if None not in energies else None
        else:
            source = "Dif"
            energies = (raw.get(wt), raw.get(mut))
            delta = _verified_dif(*energies, dif.get(mut))
            if delta is None and recheck is not None:
                source = "Stability"
                energies = recheck(folder, (wt, mut))
                delta = energies[1] - energies[0] if None not in energies else None
        row.update(wt_energy=energies[0], mut_energy=energies[1], delta=delta)
        if delta is not None:
            row["delta_source"] = source
    return runs


def _relative(path, cwd):
    """将路径写成相对于工作目录、以正斜杠分隔的形式。

    Args:
        path: 要传给 FoldX 的目标路径。
        cwd: 运行 FoldX 的工作目录。

    Returns:
        相对于 cwd 的路径字符串。
    """
    return Path(os.path.relpath(path, cwd)).as_posix()


class FoldX:
    """管理 FoldX 5.1 的结构修复、配对建模和能量计算。

    Attributes:
        executable: FoldX 可执行文件的绝对路径。
        metadata: 版本、可执行文件摘要和计算参数，修复后还包含资源文件摘要。
    """

    def __init__(self, executable: str | Path | None = None) -> None:
        """定位 FoldX 可执行文件并核对版本。

        Args:
            executable: 指定的程序名或路径。省略时优先使用 Windows 随附文件，
                否则在系统搜索路径中查找 foldx。

        Raises:
            FileNotFoundError: 无法找到可执行文件。
            subprocess.CalledProcessError: FoldX 帮助命令执行失败。
            ValueError: 帮助输出未包含所需的 FoldX 5.1 版本标识。
        """
        command = executable or (_BUNDLED if os.name == "nt" and _BUNDLED.is_file() else "foldx")
        self.executable = Path(shutil.which(str(command)) or command).resolve()
        with TemporaryDirectory() as cwd:  # FoldX may write resources even on --help.
            probe = subprocess.run([self.executable, "--help"], cwd=cwd, capture_output=True,
                                   text=True, errors="replace", check=True)
        banner = next((line.strip() for line in probe.stdout.splitlines() if "FoldX 5.1 (c)" in line), None)
        if banner is None:
            raise ValueError("This protocol requires FoldX 5.1")
        self.metadata = {"version": "5.1", "version_banner": banner, "executable": str(self.executable),
                         "executable_sha256": sha256(self.executable.read_bytes()).hexdigest(),
                         "conditions": list(_CONDITIONS), "build_options": list(_BUILD)}

    def _command(self, folder, source, cwd, command, options):
        """执行 FoldX 子命令并在输出目录记录命令行和合并日志。

        Args:
            folder: 结果、命令记录和日志的目录。
            source: 输入 PDB 文件所在的目录。
            cwd: FoldX 的工作目录。
            command: FoldX 子命令名。
            options: 附加到固定计算条件之后的命令行参数。
        """
        args = [str(self.executable), f"--command={command}", f"--pdb-dir={_relative(source, cwd)}/",
                f"--output-dir={_relative(folder, cwd)}/", *_CONDITIONS, *options]
        (folder / f"{command}.json").write_text(json.dumps({"cwd": str(cwd), "args": args}, indent=2))
        with (folder / f"{command}.log").open("wb") as log:
            # A partial batch can contain valid pairs. Read the artifacts it produced.
            subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)

    def repair(self, folder: Path) -> Path | None:
        """修复分支目录下的 input.pdb，并记录所用资源文件的摘要。

        Args:
            folder: 存放待修复结构和修复结果的分支目录。

        Returns:
            修复后 input_Repair.pdb 的路径；未生成该文件时返回 None。
        """
        cwd = folder.parent / "foldx_resources"
        cwd.mkdir(exist_ok=True)
        self._command(folder, folder, cwd, "RepairPDB", ["--pdb=input.pdb"])
        resources = [cwd / "rotabase.txt", *(cwd / "molecules").rglob("*")]
        self.metadata["resources"] = {path.relative_to(cwd).as_posix(): sha256(path.read_bytes()).hexdigest()
                                      for path in resources if path.is_file()}
        repaired = folder / "input_Repair.pdb"
        return repaired if repaired.is_file() else None

    def _batch(self, folder, source, command, models, options=()):
        """写出模型清单并批量执行指定的 FoldX 命令。

        Args:
            folder: 保存模型清单、日志和分数表的目录。
            source: 清单中各 PDB 模型所在的目录。
            command: FoldX 子命令名。
            models: 要处理的 PDB 模型文件名序列。
            options: 除模型清单外的额外命令行参数。
        """
        cwd = source.parent.parent / "foldx_resources"
        listing = folder / f"{command}_models.txt"
        listing.write_text("\n".join(models) + "\n", encoding="ascii")
        self._command(folder, source, cwd, command, [f"--pdb-list={_relative(listing, cwd)}", *options])

    def _stability(self, folder, names):
        """在 Raw 与 Dif 不一致时，对同一对模型坐标重新计算总能量。

        Args:
            folder: 原始配对模型所在目录。
            names: 野生型和突变型的 PDB 文件名，按此顺序给出。

        Returns:
            与输入文件顺序一致的两个总能量；对应分数缺失或无效时为 None。
        """
        out = folder / "stability" / Path(names[1]).stem
        out.mkdir(parents=True, exist_ok=True)
        self._batch(out, folder, "Stability", names)
        energies = []
        for name in names:
            path = out / f"{Path(name).stem}_0_ST.fxout"
            fields = path.read_text().split("\t") if path.is_file() else []
            matches = len(fields) >= 2 and PureWindowsPath(fields[0]).name == name
            energies.append(_number(fields[1]) if matches else None)
        return energies

    def model(self, folder: Path, repaired: Path, substitution: str, *, binding: bool,
              groups: tuple[str, str]) -> list[dict]:
        """为一个替换构建五对模型，按选定分支计算配对能量差。

        Args:
            folder: 保存本次替换的命令、坐标、日志和分数表的目录。
            repaired: 修复后的输入 PDB 路径。
            substitution: 由野生型、工具链名、位点及突变型拼成的 FoldX 替换字符串。
            binding: 为真时计算链组间相互作用能差，为假时核对总能量差。
            groups: 按 Group1、Group2 排列的工具链名字符串对。

        Returns:
            五轮配对的模型文件名和评分记录，无可用配对差值时 delta 为 None。

        Raises:
            FileNotFoundError: BuildModel 未生成所需的 PdbList 文件。
        """
        folder.mkdir(parents=True, exist_ok=True)
        cwd = repaired.parent.parent / "foldx_resources"
        mutations = folder / "individual_list.txt"
        mutations.write_text(substitution + ";\n", encoding="ascii")
        self._command(folder, repaired.parent, cwd, "BuildModel",
                      [f"--pdb={repaired.name}", f"--mutant-file={_relative(mutations, cwd)}", *_BUILD])
        if binding:
            listed = (folder / f"PdbList_{repaired.stem}.fxout").read_text().splitlines()
            names = [PureWindowsPath(entry).name for entry in listed]
            available = [name for name in names if (folder / name).is_file()]
            if available:
                self._batch(folder, folder, "AnalyseComplex", available, [f"--analyseComplexChains={','.join(groups)}"])
        return _runs(folder, repaired.stem, substitution, binding, groups, self._stability)
