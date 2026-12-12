"""Calculate distances from wild-type target residues to a partner chain."""

import numpy as np
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from scipy.spatial import cKDTree


def partner_distances(target_residues: dict[int, Residue], partner: Chain) -> dict[int, float]:
    """Calculate S04, the shortest heavy-atom distance to the partner in Å.

    Args:
        target_residues: Requested sites mapped to resolved heavy-atom residues.
        partner: Partner chain containing selected heavy atoms. It may be empty.

    Returns:
        A distance per target position, or NaN for each site without a partner.
    """
    if not partner or not target_residues:
        return dict.fromkeys(target_residues, np.nan)

    tree = cKDTree([atom.coord for atom in partner.get_atoms()])
    distances = {}
    for position, residue in target_residues.items():
        nearest, _ = tree.query([atom.coord for atom in residue])
        distances[position] = float(nearest.min())
    return distances
