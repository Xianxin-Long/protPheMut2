"""基于重原子坐标计算野生型参考残基及伙伴链的几何特征。"""

from collections.abc import Iterable, Set

import numpy as np
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from scipy.spatial import cKDTree


# Allow for float64 distance arithmetic at the inclusive 5 Å boundary.
_CONTACT_RADIUS = 5.0 + 1e-12


def _coordinates(residue: Residue) -> np.ndarray:
    """按原子遍历顺序提取残基的重原子坐标。

    Args:
        residue: 已筛选重原子的残基。

    Returns:
        每个原子一行的双精度笛卡尔坐标数组。
    """
    return np.array([atom.coord for atom in residue], dtype=np.float64)


def _atom_index(residues: Iterable[tuple[int, Residue]]) -> tuple[cKDTree, list[int]]:
    """为残基集合的重原子建立空间索引。

    Args:
        residues: 非空的残基标识与残基对象配对序列。

    Returns:
        重原子坐标的 k-d 树，以及按相同原子顺序排列的所属残基标识。
    """
    coords = []
    owners = []
    for site, residue in residues:
        coords.append(_coordinates(residue))
        owners.extend([site] * len(residue))
    return cKDTree(np.concatenate(coords)), owners


def _contact_residues(coords: np.ndarray, tree: cKDTree, owners: list[int]) -> set[int]:
    """查找与查询原子相距不超过 5 Å 的残基。

    Args:
        coords: 查询残基的重原子坐标，每行对应一个原子。
        tree: 候选接触原子的空间索引。
        owners: 与空间索引中各原子逐项对应的残基标识。

    Returns:
        至少有一个重原子满足距离条件的残基标识集合。
    """
    neighbors = tree.query_ball_point(coords, _CONTACT_RADIUS)
    return {owners[atom] for atoms in neighbors for atom in atoms}


def contact_features(
    target_residues: dict[int, Residue],
    partner: Chain,
    positions: Set[int],
) -> dict[int, tuple[int, float, int | float]]:
    """按参考位点计算链内非局部接触数及伙伴链接触特征。

    Args:
        target_residues: 从 1 开始的参考位点到已解析目标残基的映射，
            包含无突变的位点。各残基仅含选定的重原子。
        partner: 仅含选定重原子的伙伴链，可为空链。
        positions: 要计算特征的已映射参考位点集合。

    Returns:
        以参考位点为键的字典。每个值依次为 5 Å 内且序列位置相差大于 2 的
        链内残基数（S03）、到伙伴链的最短重原子距离（S05，Å）和 5 Å 内
        的伙伴链残基数（S06）。伙伴链为空时后两项均为 NaN。
    """
    if not positions:
        return {}

    target_tree, target_sites = _atom_index(target_residues.items())
    if partner:
        partner_tree, partner_sites = _atom_index(enumerate(partner))

    features = {}
    for site in positions:
        coords = _coordinates(target_residues[site])
        contacts = _contact_residues(coords, target_tree, target_sites)
        nonlocal_count = sum(abs(other - site) > 2 for other in contacts)
        if partner:
            distances, _ = partner_tree.query(coords)
            min_distance = float(distances.min())
            partner_count = len(_contact_residues(coords, partner_tree, partner_sites))
            features[site] = nonlocal_count, min_distance, partner_count
        else:
            features[site] = nonlocal_count, np.nan, np.nan
    return features
