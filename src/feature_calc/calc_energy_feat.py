"""Encode FoldX 5.1 stability (G01) and binding (G02) changes in kcal/mol."""

from collections.abc import Collection, Sequence
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
from tempfile import mkdtemp

from scripts.residue_mapping import read_fasta_1
from src.utils.energy_structure import prepare_structure
from src.utils.foldx import FoldX
from src.utils.mutations import read_mutations


_BRANCHES = {"A": "G01", "AB": "G02"}


def _summary(runs):
    """汇总突变型与配对野生型的 FoldX 能量差，单位为 kcal/mol。

    Args:
        runs: 配对运行记录，每项的 delta 为能量差或表示无有效结果的 None。

    Returns:
        包含有效配对数、均值、样本标准差、极差和原始记录的字典。恰有五个
        有效配对时计算均值，至少两个时计算标准差，至少一个时计算极差。
    """
    deltas = [run["delta"] for run in runs if run["delta"] is not None]
    return {
        "value": mean(deltas) if len(deltas) == 5 else None, "n_valid": len(deltas),
        "sd": stdev(deltas) if len(deltas) > 1 else None,
        "range": max(deltas) - min(deltas) if deltas else None,
        "runs": runs,
    }


def _call_foldx(operation, *args, **kwargs):
    """调用 FoldX 后端，允许个别任务失败后继续处理其他任务。

    Args:
        operation: FoldX 构造器或后端操作。
        *args: 传给操作的位置参数。
        **kwargs: 传给操作的关键字参数。

    Returns:
        操作返回值；遇到读写、值解析或子进程错误时返回 None。
    """
    try:
        return operation(*args, **kwargs)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class EnergyEncoder:
    """Compute G01 on the mutated chain and G02 on the declared A/B chain groups.

    Use author chain IDs and a one-based reference-to-structure mapping CSV.
    The first chain of group A carries the mutation. Omit chain_b for a monomer.
    encode() adds both features to mutations in input order. run_dir contains
    the paired energies, their summary and the original FoldX files.
    """

    def __init__(
        self,
        path: str | Path,
        pdb_path: str | Path | None,
        mapping_path: str | Path | None,
        *,
        chain_a: str | Sequence[str] = "A",
        chain_b: str | Sequence[str] | None = None,
        reference_fasta: str | Path | None = None,
        low_confidence_sites: Collection[int] = (),
        interface_reliable: bool = True,
        output_dir: str | Path = "output/energy",
        foldx_executable: str | Path | None = None,
    ) -> None:
        """载入突变并设置 FoldX 稳定性与结合能计算所用的链及文件。

        Args:
            path: 突变文件路径，每行包含标识符和形如 A42V 的替换。
            pdb_path: 野生型 PDB 或 mmCIF 路径，可为空。
            mapping_path: 从 1 开始的参考位置到作者残基编号与插入码的映射 CSV 路径。
            chain_a: A 组作者链标识或标识序列，第一条链携带突变。
            chain_b: B 组作者链标识或标识序列，单体可省略此项。
            reference_fasta: 可选的参考 FASTA，用第一条序列核对野生型残基。
            low_confidence_sites: 不参与能量计算的参考位点，从 1 开始编号。
            interface_reliable: 是否允许对具有复合物输入的结构计算 G02。
            output_dir: 存放每次独立运行的 FoldX 文件和能量清单的目录。
            foldx_executable: FoldX 可执行文件路径，省略时由后端查找。
        """
        self.group_a = (chain_a,) if isinstance(chain_a, str) else tuple(chain_a)
        self.group_b = (chain_b,) if isinstance(chain_b, str) else tuple(chain_b or ())
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        self.reference = read_fasta_1(reference_fasta) if reference_fasta is not None else None
        self.low_confidence_sites = set(low_confidence_sites)
        self.interface_reliable = interface_reliable
        self.output_dir = Path(output_dir)
        self.foldx_executable = foldx_executable
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        """按输入顺序替换突变记录并清除上一次运行的目录引用。

        Args:
            path: 每行包含标识符和一个单氨基酸替换的文本文件路径。
        """
        self.mutations = read_mutations(path)
        self.run_dir = None

    def _save_manifest(self, manifest):
        """将本次运行的能量清单写到临时文件，再替换正式清单。

        Args:
            manifest: 可序列化为 JSON 的运行上下文及每个突变的计算结果。
        """
        path = self.run_dir / "energy_manifest.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)

    def _score_branch(self, backend, branch, groups, variants):
        """修复一次分支结构，按突变建立各自的野生型配对并原位记录结果。

        Args:
            backend: 执行结构修复和突变建模的 FoldX 后端。
            branch: A 表示单链稳定性 G01，AB 表示链组间的结合能 G02。
            groups: 传给 FoldX 的两组工具链标识，单链分支的第二组为空串。
            variants: 通过位点筛选的突变记录，在对应的 G01 或 G02 字段写入汇总。
        """
        feature = _BRANCHES[branch]
        folder = self.run_dir / branch
        repaired = _call_foldx(backend.repair, folder)
        if repaired is None:
            return
        for variant in variants:
            model_dir = folder / variant["variant_id"]
            directory = model_dir.relative_to(self.run_dir).as_posix()
            runs = _call_foldx(backend.model, model_dir, repaired, variant["substitution"],
                               binding=branch == "AB", groups=groups)
            result = _summary(runs or [])
            result["directory"] = directory
            result["build_tables"] = {
                kind: path.name for kind in ("PdbList", "Raw", "Dif", "Average")
                if (path := model_dir / f"{kind}_{repaired.stem}.fxout").is_file()
            }
            variant[feature] = result

    def encode(self) -> None:
        """Write G01/G02 in input order, with NaN wherever five pairs are unavailable."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = Path(mkdtemp(prefix="foldx-", dir=self.output_dir)).resolve()
        sites, groups, context = prepare_structure(
            self.pdb_path, self.mapping_path, self.group_a, self.group_b, self.run_dir)

        variants = {}
        jobs = []
        for record in self.mutations:
            key, pos, wt = record["mutation"], record["position"], record["wt"]
            if key in variants:
                continue
            site = sites.get(pos)
            variant = {"variant_id": key, "ref_position": pos, "site": site,
                       "substitution": f"{wt}A{site['tool_number']}{record['mut']}" if site else None,
                       "G01": _summary([]), "G02": _summary([])}
            variants[key] = variant
            reference_matches = self.reference is None or self.reference[pos - 1:pos] == wt
            if (site and site["complete_backbone"] and site["wt"] == wt
                    and reference_matches and pos not in self.low_confidence_sites):
                jobs.append(variant)

        backend = _call_foldx(FoldX, self.foldx_executable) if jobs else None
        manifest = {
            "unit": "kcal/mol", "difference": "mutant - matched wild type",
            "required_pairs": 5, "sd_ddof": 1, "structure": context,
            "reference_sequence_sha256": sha256(self.reference.encode()).hexdigest() if self.reference else None,
            "author_chain_groups": [self.group_a, self.group_b], "tool_chain_groups": groups,
            "interface_reliable": self.interface_reliable,
            "low_confidence_sites": sorted(self.low_confidence_sites),
            "input_order": [r["mutation"] for r in self.mutations], "variants": variants,
            "foldx": backend.metadata if backend else None,
        }
        self._save_manifest(manifest)
        if backend:
            self._score_branch(backend, "A", ("A", ""), jobs)
            self._save_manifest(manifest)
            if self.interface_reliable and (self.run_dir / "AB" / "input.pdb").is_file():
                self._score_branch(backend, "AB", groups, jobs)
                self._save_manifest(manifest)

        for record in self.mutations:
            variant = variants[record["mutation"]]
            for feature in _BRANCHES.values():
                value = variant[feature]["value"]
                record[feature] = value if value is not None else math.nan
