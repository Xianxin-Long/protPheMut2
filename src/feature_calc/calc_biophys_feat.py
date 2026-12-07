"""Calculate biophysical differences P01–P06 in mutation-file order."""

from math import nan

from src.utils.mutations import read_mutations


# Kyte–Doolittle hydropathy index
# AAindex: KYTJ820101
HYDROPHOBICITY = {
    "A":  1.8, "C":  2.5, "D": -3.5, "E": -3.5,
    "F":  2.8, "G": -0.4, "H": -3.2, "I":  4.5,
    "K": -3.9, "L":  3.8, "M":  1.9, "N": -3.5,
    "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8,
    "T": -0.7, "V":  4.2, "W": -0.9, "Y": -1.3,
}

# Fauchère et al. normalized van der Waals volume (dimensionless), AAindex FAUJ880103.
SIDE_CHAIN_VOLUME = {
    "A": 1.00, "C": 2.43, "D": 2.78, "E": 3.78,
    "F": 5.89, "G": 0.00, "H": 4.66, "I": 4.00,
    "K": 4.77, "L": 4.00, "M": 4.43, "N": 2.95,
    "P": 2.72, "Q": 3.95, "R": 6.13, "S": 1.60,
    "T": 2.60, "V": 3.00, "W": 8.08, "Y": 6.47,
}

# Simplified side-chain charge: D/E = -1, K/R = +1, all others (including H) = 0.
CHARGE = dict.fromkeys(HYDROPHOBICITY, 0.0) | {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0}

# Feature convention: only F/W/Y count as aromatic; H is excluded.
AROMATICITY = {aa: float(aa in "FWY") for aa in HYDROPHOBICITY}
PRO = {aa: float(aa == "P") for aa in HYDROPHOBICITY}
GLY = {aa: float(aa == "G") for aa in HYDROPHOBICITY}

_SCALES = {
    "P01": HYDROPHOBICITY,
    "P02": SIDE_CHAIN_VOLUME,
    "P03": CHARGE,
    "P04": AROMATICITY,
    "P05": PRO,
    "P06": GLY,
}


class BiophysEncoder:
    """Adds mutant-minus-wild-type biophysical features to mutation records."""

    def __init__(self, path: str) -> None:
        """Load single amino acid substitutions for encoding.

        Args:
            path: Mutation file with an identifier and a substitution such as
                A42V on each line.
        """
        self.read_mutations(path)

    def read_mutations(self, path: str) -> None:
        """Replaces mutation records with entries read from a text file.

        Existing records and their features are preserved if reading or parsing
        fails. New records replace them only after the whole file is parsed.

        Args:
            path: Path to a file with an identifier and a mutation such as
                A42V on each line. Residue positions are one-based.

        Raises:
            OSError: If the mutation file cannot be read.
            ValueError: If a line does not have two fields or its mutation
                position cannot be parsed as an integer.
        """
        self.mutations = read_mutations(path)

    def encode(self) -> None:
        """Adds P01-P06 in place, each using the signed difference mut - wt.

        P01 is Kyte-Doolittle hydropathy. P02 is the FAUJ880103 normalized
        van der Waals volume. P03 is simplified charge. P04 is the F/W/Y
        aromatic indicator.
        P05 and P06 are Pro and Gly indicators, respectively: introduction is
        +1, removal is -1, and no change is 0. A residue absent from a scale
        gives NaN for that feature.
        """
        for record in self.mutations:
            mut = record["mut"]
            wt = record["wt"]
            for feature, scale in _SCALES.items():
                record[feature] = scale.get(mut, nan) - scale.get(wt, nan)
