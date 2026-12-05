"""Regression checks for branch-specific, paired FoldX energy features."""

import json
import math
from unittest.mock import Mock, patch

import pytest

from src.feature_calc import calc_energy_feat as energy
from src.utils.foldx import FoldX, _runs


@pytest.fixture
def inputs(tmp_path):
    """生成带插入码、缺失骨架氧和未映射位点的三链结构。

    Args:
        tmp_path: pytest 提供的临时目录。

    Returns:
        PDB 文件与参考位点映射表的路径。
    """
    residues = [
        ("X", 10, " ", "GLY"), ("X", 10, "A", "ALA"), ("X", 11, " ", "VAL"),
        ("Y", 10, " ", "GLY"), ("Z", 10, " ", "GLY"),
    ]
    atoms = []
    for idx, (chain, number, insertion, residue) in enumerate(residues):
        names = ["N", "CA", "C", "O"]
        if residue == "ALA":
            names.append("CB")
        if residue == "VAL":
            names.remove("O")
        for j, name in enumerate(names):
            atoms.append(
                f"ATOM  {len(atoms) + 1:5d} {name:4s} {residue} {chain}{number:4d}{insertion}"
                f"   {float(idx * 4):8.3f}{float(j):8.3f}{0.0:8.3f}"
                f"  1.00 20.00          {name[0]:>2s}\n"
            )
    pdb = tmp_path / "input.pdb"
    pdb.write_text("".join(atoms) + "END\n")
    mapping = tmp_path / "mapping.csv"
    mapping.write_text("ref_pos,struct_resnum,insertion_code\n4,10,\n5,10,A\n6,11,\n7,,\n")
    return pdb, mapping


def encoder(tmp_path, inputs, variants, *, chain_a="X", **kwargs):
    """按给定顺序写出突变记录并创建能量编码器。

    Args:
        tmp_path: 存放输入记录和计算输出的临时目录。
        inputs: PDB 和映射表的路径对。
        variants: 单氨基酸替换字符串序列，可包含重复项。
        chain_a: 目标链或链组的作者标识。
        **kwargs: 传给能量编码器的其他选项。

    Returns:
        已载入突变记录的 EnergyEncoder。
    """
    mutations = tmp_path / "variants.txt"
    mutations.write_text("".join(f"target {v}\n" for v in variants))
    return energy.EnergyEncoder(
        mutations, *inputs, chain_a=chain_a, output_dir=tmp_path / "results", **kwargs,
    )


@pytest.fixture
def backend():
    """为编码器提供能区分分支与替换类型的 FoldX 替身。

    Yields:
        可检查 repair 和 model 调用记录的 Mock 对象。
    """
    backend = Mock()
    backend.metadata = {"version": "FoldX 5.1 (test double)"}

    def repair(folder):
        """用原始坐标生成替身的修复结构。

        Args:
            folder: 含 input.pdb 的分支目录。

        Returns:
            生成的修复结构路径。
        """
        path = folder / "input_Repair.pdb"
        path.write_text((folder / "input.pdb").read_text())
        return path

    def model(folder, repaired, substitution, *, binding, groups):
        """按分支和替换类型生成五轮确定的配对能量差。

        Args:
            folder: 该替换的建模目录。
            repaired: 应已生成的修复结构路径。
            substitution: FoldX 替换字符串。
            binding: 是否计算结合能分支。
            groups: 编码器指定的两组工具链名。

        Returns:
            含轮次和能量差的五条记录。
        """
        assert repaired.is_file()
        offset = (10 if binding else 0) + (20 if substitution.endswith("G") else 0)
        return [{"run": i, "delta": float(i + 1 + offset)} for i in range(5)]

    backend.repair.side_effect = repair
    backend.model.side_effect = model
    with patch.object(energy, "FoldX", return_value=backend):
        yield backend


@pytest.mark.parametrize(("chain_a", "chain_b", "groups"), [
    ("X", ("Y", "Z"), ("A", "BC")), (("X", "Y"), "Z", ("AB", "C")),
])
def test_independent_branches_and_substitution_order(tmp_path, inputs, backend, chain_a, chain_b, groups):
    """核对两分支独立修复、各替换去重建模及结果按输入顺序返回。

    Args:
        tmp_path: 当前测试的临时目录。
        inputs: 三链 PDB 和映射表。
        backend: 记录修复和建模调用的 FoldX 替身。
        chain_a: 携带突变的作者链或链组。
        chain_b: 伙伴作者链或链组。
        groups: 复合物分支预期接收的工具链组。
    """
    variants = ["A5G", "A5V", "A5G"]
    result = encoder(tmp_path, inputs, variants, chain_a=chain_a, chain_b=chain_b)
    result.encode()

    # Both branches must start with the same observed A coordinates before repair.
    raw_inputs = []
    for call in backend.repair.call_args_list:
        path = call.args[0] / "input.pdb"
        raw_inputs.append([line for line in path.read_text().splitlines() if line.startswith("ATOM")])
    assert len(raw_inputs) == 2
    raw_inputs.sort(key=len)
    monomer, complex_ = raw_inputs
    assert {line[21] for line in monomer} == {"A"}
    assert {line[21] for line in complex_} == {"A", "B", "C"}
    assert [line[12:54] for line in monomer] == [line[12:54] for line in complex_ if line[21] == "A"]
    target_num = int(next(line[22:26] for line in monomer if line[17:20] == "ALA"))
    for binding in (False, True):
        calls = [c for c in backend.model.call_args_list if c.kwargs["binding"] == binding]
        assert {c.args[2] for c in calls} == {f"AA{target_num}V", f"AA{target_num}G"}
        assert len({c.args[1] for c in calls}) == 1
        assert all(c.kwargs["groups"] == (groups if binding else ("A", "")) for c in calls)
    assert len({c.args[1] for c in backend.model.call_args_list}) == 2
    assert [r["mutation"] for r in result.mutations] == variants
    assert [(r["G01"], r["G02"]) for r in result.mutations] == [(23, 33), (3, 13), (23, 33)]
    manifest = json.loads((result.run_dir / "energy_manifest.json").read_text(encoding="utf-8"))
    assert manifest["input_order"] == variants
    g01 = manifest["variants"]["A5V"]["G01"]
    assert (g01["n_valid"], g01["range"], g01["sd"]) == (5, 4, pytest.approx(math.sqrt(2.5)))


@pytest.mark.parametrize("failed_branch", [False, True], ids=["A", "AB"])
def test_incomplete_pair_invalidates_only_its_own_feature(tmp_path, inputs, backend, failed_branch):
    """验证四对有效结果产生缺失值，另一分支保留真实的零均值。

    Args:
        tmp_path: 当前测试的临时目录。
        inputs: 三链 PDB 和映射表。
        backend: 使用测试配对结果的 FoldX 替身。
        failed_branch: 为真时使结合能分支少一对，为假时使稳定性分支少一对。
    """
    def partial(folder, repaired, substitution, *, binding, groups):
        """仅在选定分支的最后一轮返回缺失能量差。

        Args:
            folder: 替换的建模目录。
            repaired: 修复后的结构路径。
            substitution: FoldX 替换字符串。
            binding: 当前调用是否属于结合能分支。
            groups: 两组工具链名。

        Returns:
            五轮配对记录，完整分支的能量差均值为零。
        """
        values = [-2.0, 0.0, -1.0, 1.0, None if binding == failed_branch else 2.0]
        return [{"run": i, "delta": d} for i, d in enumerate(values)]

    backend.model.side_effect = partial
    result = encoder(tmp_path, inputs, ["A5V"], chain_b="Y")
    result.encode()
    failed, valid = ("G02", "G01") if failed_branch else ("G01", "G02")
    assert result.mutations[0][valid] == 0.0
    assert math.isnan(result.mutations[0][failed])
    manifest = json.loads((result.run_dir / "energy_manifest.json").read_text(encoding="utf-8"))
    summary = manifest["variants"]["A5V"][failed]
    assert summary["n_valid"] == 4 and summary["value"] is None
    assert all({"reason", "detail"}.isdisjoint(row) for row in (summary, result.mutations[0]))
    assert "tool_errors" not in manifest
    assert not hasattr(result, "qc") and not hasattr(result, "tool_errors")


def test_missing_partner_backbone_mapping_and_wt(tmp_path, inputs, backend):
    """验证单体仍有稳定性，而骨架、映射或野生型不匹配的位点保持缺失。

    Args:
        tmp_path: 当前测试的临时目录。
        inputs: 含插入码和骨架缺失的 PDB 及其映射表。
        backend: 记录实际建模次数的 FoldX 替身。
    """
    with inputs[1].open("a") as handle:
        handle.write("8,invalid,\n")
    result = encoder(tmp_path, inputs, ["A5V", "V6A", "A7V", "G5A", "A8V"])
    result.encode()
    assert result.mutations[0]["G01"] == 3
    assert math.isnan(result.mutations[0]["G02"])
    for row in result.mutations[1:]:
        assert math.isnan(row["G01"]) and math.isnan(row["G02"])
    assert backend.model.call_count == 1


@pytest.mark.parametrize("missing", ["pdb", "mapping"])
def test_missing_inputs_keep_rows_without_guessing_residues(tmp_path, inputs, backend, missing):
    """验证缺少结构或映射时保留全部突变记录及缺失特征。

    Args:
        tmp_path: 当前测试的临时目录。
        inputs: 供测试选取的结构和映射文件。
        backend: 用于核查修复调用的 FoldX 替身。
        missing: 指示同时省略 PDB，或只省略映射。
    """
    pdb = None if missing == "pdb" else inputs[0]
    result = encoder(tmp_path, (pdb, None), ["A5V", "G10V"], chain_b="Y")
    result.encode()
    assert [r["mutation"] for r in result.mutations] == ["A5V", "G10V"]
    assert all(math.isnan(r[f]) for r in result.mutations for f in ("G01", "G02"))
    backend.repair.assert_not_called()


def test_confidence_and_reference_filter_only_affected_branches(tmp_path, inputs, backend):
    """核对位点置信度、界面置信度和参考野生型各自的筛选范围。

    Args:
        tmp_path: 保存参考 FASTA 和输出的临时目录。
        inputs: 含两个可区分参考位点的 PDB 及映射表。
        backend: 用于核查实际建模次数的 FoldX 替身。
    """
    # X:10 is ref G4; X:10A is ref A5. Low interface confidence blocks G02.
    result = encoder(tmp_path, inputs, ["G4V", "A5V"], chain_b="Y",
                     low_confidence_sites=(4,), interface_reliable=False)
    result.encode()
    assert math.isnan(result.mutations[0]["G01"])
    assert result.mutations[1]["G01"] == 3
    assert all(math.isnan(r["G02"]) for r in result.mutations)
    assert backend.model.call_count == 1

    fasta = tmp_path / "ref.fasta"
    fasta.write_text(">X\nGGGGG\n")  # Structure has A at position 5.
    result = encoder(tmp_path, inputs, ["A5V"], chain_b="Y", reference_fasta=fasta)
    result.encode()
    assert all(math.isnan(result.mutations[0][feature]) for feature in ("G01", "G02"))
    assert backend.model.call_count == 1


@pytest.mark.parametrize("missing", ["reference", "structure"])
def test_unreadable_feature_input_leaves_nan(tmp_path, inputs, backend, missing):
    """核对无法读取的参考序列或无模型的结构均不产生能量特征。

    Args:
        tmp_path: 当前测试的临时目录。
        inputs: 可用的 PDB 和映射文件路径。
        backend: 可监测 FoldX 调用的后端替身。
        missing: 用不可用输入替换参考序列或结构。
    """
    pdb, mapping = inputs
    reference = None
    if missing == "reference":
        reference = tmp_path / "absent.fasta"
    else:
        pdb.write_text("END\n")
    result = encoder(tmp_path, (pdb, mapping), ["A5V"], chain_b="Y", reference_fasta=reference)
    result.encode()
    row = result.mutations[0]
    assert math.isnan(row["G01"]) and math.isnan(row["G02"])
    assert row.keys() == {"mutation", "position", "wt", "mut", "G01", "G02"}
    backend.repair.assert_not_called()


@pytest.fixture
def foldx_tables(tmp_path, inputs):
    """按 FoldX 5.1 布局生成十个模型，打乱表格行以测试按模型名配对。

    Args:
        tmp_path: 用于写入模型和能量表的临时目录。
        inputs: 提供目标链和伙伴链坐标的 PDB 及映射表。

    Returns:
        含五对模型与能量结果的单体目录和复合物目录。
    """
    source = inputs[0].read_text().splitlines()
    target = [line for line in source if line[17:20] == "ALA"]
    partner = [line[:21] + "B" + line[22:] for line in source if line[21:22] == "Y"]
    monomer_dir, complex_dir = tmp_path / "A", tmp_path / "AB"
    monomer_dir.mkdir()
    complex_dir.mkdir()
    names = []
    raw = []
    dif = []
    header = "FoldX 5.1 (2011)\nPDB file analysed: batch\nOutput type: BuildModel\n"
    table = header + "Pdb\ttotal energy\tBackbone Hbond\n"
    interaction = (
        header.replace("BuildModel", "AnalyseComplex")
        + "Pdb\tGroup1\tGroup2\tIntraclashesGroup1\tIntraclashesGroup2\tInteraction Energy\n"
    )
    for wt in (False, True):
        for i in range(5):
            stem = ("WT_" if wt else "") + f"input_Repair_1_{i}"
            name = stem + ".pdb"
            names.append(name)
            resname = "ALA" if wt else "GLY"
            modeled = [line[:17] + resname + " A   3 " + line[27:] for line in target
                       if wt or line[12:16].strip() != "CB"]
            (monomer_dir / name).write_text("\n".join(modeled + ["END"]) + "\n")
            (complex_dir / name).write_text("\n".join(modeled + partner + ["END"]) + "\n")
            raw.append(f"{name}\t{10 * i + (0 if wt else i - 2)}\t999")
            if not wt:
                dif.append(f"{name}\t{i - 2}\t999")
            energy_ab = -i if wt else 4 - 2 * i
            (complex_dir / f"Interaction_{stem}_AC.fxout").write_text(
                interaction + f"./{name}\tA\tB\t88\t99\t{energy_ab}\n"
            )

    for folder in (monomer_dir, complex_dir):
        (folder / "PdbList_input_Repair.fxout").write_text("\n".join(names) + "\n")
        (folder / "Raw_input_Repair.fxout").write_text(table + "\n".join(reversed(raw)) + "\n")
        (folder / "Dif_input_Repair.fxout").write_text(table + "\n".join(reversed(dif)) + "\n")
    return monomer_dir, complex_dir


def test_paired_raw_dif_and_interaction_tables(foldx_tables):
    """核对分支内的配对差值，并确认损坏的能量行只影响对应轮次。

    Args:
        foldx_tables: 单体与复合物的配对模型和能量表目录。
    """
    monomer_dir, complex_dir = foldx_tables

    def read(binding):
        """读取指定能量分支的五轮记录。

        Args:
            binding: 为真时读取复合物结合能，为假时读取单体稳定性。

        Returns:
            按运行编号排序的配对记录。
        """
        folder = complex_dir if binding else monomer_dir
        groups = ("A", "B") if binding else ("A", "")
        names = (folder / "PdbList_input_Repair.fxout").read_text().splitlines()
        return sorted(_runs(folder, "input_Repair", "AA3G", binding, groups, names),
                      key=lambda r: r["run"])

    assert [r["delta"] for r in read(False)] == [-2, -1, 0, 1, 2]
    assert [r["delta"] for r in read(True)] == [4, 3, 2, 1, 0]
    # Corrupt just run 0's Dif and run 1's chain groups. The other branch
    # and the intact runs still have their own matched raw measurements.
    dif = monomer_dir / "Dif_input_Repair.fxout"
    dif.write_text(dif.read_text().replace("_1_0.pdb\t-2\t", "_1_0.pdb\t2\t"))
    wrong = complex_dir / "Interaction_WT_input_Repair_1_1_AC.fxout"
    wrong.write_text(wrong.read_text().replace("\tA\tB\t", "\tA\tC\t"))
    mono, complex_ = read(False), read(True)
    assert [r["delta"] for r in mono] == [None, -1, 0, 1, 2]
    assert [r["delta"] for r in complex_] == [4, None, 2, 1, 0]
    assert all({"reason", "detail"}.isdisjoint(row) for row in mono + complex_)


def test_stability_rechecks_only_disputed_pairs(foldx_tables):
    """验证 Stability 仅重新评分 Raw 与 Dif 差值不符的模型对。

    Args:
        foldx_tables: 含原始模型及配对分数表的单体和复合物目录。
    """
    folder, _ = foldx_tables
    dif = folder / "Dif_input_Repair.fxout"
    dif.write_text(dif.read_text().replace("_1_0.pdb\t-2\t", "_1_0.pdb\t2\t")
                   .replace("_1_1.pdb\t-1\t", "_1_1.pdb\t1\t"))
    submitted = set()

    def stability_output(output_dir, source, cwd, command, options):
        """模拟 Stability 输出，并保留一个缺少野生型分数的配对。

        Args:
            output_dir: 写入总能量表的目录。
            source: 待评分模型所在目录。
            cwd: 用于解析批量模型清单路径的工作目录。
            command: 应当调用的 Stability 子命令。
            options: 包含模型名称或清单路径的命令参数。
        """
        assert command == "Stability"
        args = dict(option.split("=", 1) for option in options)
        if "--pdb" in args:
            names = [args["--pdb"]]
        else:
            names = (cwd / args["--pdb-list"]).read_text().splitlines()
        for name in names:
            submitted.add(name)
            if name == "WT_input_Repair_1_1.pdb":
                continue
            value = 8.99654 if name.startswith("WT_") else 10.8696
            # Actual Stability output has no header, and starts with the
            # source model path followed by total energy and the energy terms.
            path = output_dir / (name.removesuffix(".pdb") + "_0_ST.fxout")
            path.write_text(f"../A/{name}\t{value}\t-3.47226\t-3.47226\t-3.30652\n")

    with patch.object(FoldX, "__init__", return_value=None):
        tool = FoldX()
    with patch.object(tool, "_command", side_effect=stability_output):
        names = (folder / "PdbList_input_Repair.fxout").read_text().splitlines()
        rows = _runs(folder, "input_Repair", "AA3G", False, ("A", ""), names, recheck=tool._stability)
    assert submitted == {
        f"{prefix}input_Repair_1_{run}.pdb" for run in (0, 1) for prefix in ("", "WT_")
    }
    assert rows[0]["delta"] == pytest.approx(10.8696 - 8.99654)
    assert rows[0]["delta_source"] == "Stability"
    assert rows[1]["delta"] is None
    assert [row["delta"] for row in rows[2:]] == [0, 1, 2]
