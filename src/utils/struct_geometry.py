"""Calculate heavy-atom geometry for wild-type reference residues and their partner."""

from collections.abc import Iterable, Set

import numpy as np
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from scipy.spatial import cKDTree


# Allow for float64 distance arithmetic at the inclusive 5 Å boundary.
_CONTACT_RADIUS = 5.0 + 1e-12


def _coordinates(residue: Residue) -> np.ndarray:
    """Collect a residue's heavy-atom coordinates in atom iteration order.

    Args:
        residue: Residue containing the selected heavy atoms.

    Returns:
        A double-precision Cartesian coordinate array with one row per atom.
    """
    return np.array([atom.coord for atom in residue], dtype=np.float64)


def _atom_index(residues: Iterable[tuple[int, Residue]]) -> tuple[cKDTree, list[int]]:
    """Build a spatial index over the heavy atoms of a set of residues.

    Args:
        residues: Nonempty iterable of (residue identifier, residue) pairs.

    Returns:
        A k-d tree of atom coordinates and a list giving the residue identifier
        for each atom in tree order.
    """
    coords = []
    owners = []
    for site, residue in residues:
        coords.append(_coordinates(residue))
        owners.extend([site] * len(residue))
    return cKDTree(np.concatenate(coords)), owners


def _contact_residues(coords: np.ndarray, tree: cKDTree, owners: list[int]) -> set[int]:
    """Find residues with at least one heavy atom within 5 Å of a query atom.

    Args:
        coords: Query coordinates with one heavy atom per row.
        tree: Spatial index of candidate contact atoms.
        owners: Residue identifiers in the same order as atoms in the index.

    Returns:
        The set of residue identifiers meeting the inclusive distance threshold.
    """
    neighbors = tree.query_ball_point(coords, _CONTACT_RADIUS)
    return {owners[atom] for atoms in neighbors for atom in atoms}


def contact_features(
    target_residues: dict[int, Residue],
    partner: Chain,
    positions: Set[int],
) -> dict[int, tuple[int, float, int | float]]:
    """Calculate intrachain and partner-chain contact features at mapped sites.

    Args:
        target_residues: Mapping from one-based reference positions to resolved
            target residues, including unmutated positions. Each residue contains
            only the selected heavy atoms.
        partner: Partner chain containing selected heavy atoms. It may be empty.
        positions: Mapped reference positions to score.

    Returns:
        A dictionary keyed by reference position. Each value contains the
        number of same-chain residues within 5 Å and more than two positions
        away in sequence (S03), the minimum heavy-atom distance to the partner
        in Å (S05), and the number of partner residues within 5 Å (S06).
        An empty partner chain yields NaN for S05 and S06.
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
