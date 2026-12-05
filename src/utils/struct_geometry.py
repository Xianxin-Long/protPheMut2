"""Heavy-atom geometry of mapped wild-type residues and their partner."""

from collections.abc import Iterable

import numpy as np
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from scipy.spatial import cKDTree


# Allow for float64 distance arithmetic at the inclusive 5 Å boundary.
_CONTACT_RADIUS = 5.0 + 1e-12


def _coordinates(residue: Residue) -> np.ndarray:
    return np.array([atom.coord for atom in residue], dtype=np.float64)


def _atom_index(residues: Iterable[tuple[int, Residue]]) -> tuple[cKDTree, list[int]]:
    coords = []
    owners = []
    for site, residue in residues:
        coords.append(_coordinates(residue))
        owners.extend([site] * len(residue))
    return cKDTree(np.concatenate(coords)), owners


def _contact_residues(coords: np.ndarray, tree: cKDTree, owners: list[int]) -> set[int]:
    neighbors = tree.query_ball_point(coords, _CONTACT_RADIUS)
    return {owners[atom] for atoms in neighbors for atom in atoms}


def contact_features(
    target_residues: dict[int, Residue],
    partner: Chain,
    positions: set[int],
) -> dict[int, tuple[int, float, int | float]]:
    """Returns S03, S05 (Å) and S06 by reference position.

    The target mapping includes all resolved reference residues, including
    sites without mutations. Both inputs contain selected heavy atoms only.
    An empty partner chain yields NaN for the two partner features.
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
