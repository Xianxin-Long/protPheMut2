"""Test D01–D04 values, model failures, and reference residue mapping."""

from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.feature_calc.calc_dynamics_feat import DynamicsEncoder


_KEYS = ("D01", "D02", "D03", "D04")


@unittest.skipUnless(find_spec("prody"), "requires ProDy")
class DynamicsEncoderTests(unittest.TestCase):
    """Test single-chain dynamics and independent model failures through the encoder."""

    def encode(self, coordinates, mutations, **options):
        """Encode the mutations using a temporary chain X structure with an insertion code.

        Args:
            coordinates: Cα coordinates in reference sequence order.
            mutations: Substitution strings in input order.
            **options: Additional keyword arguments for the encoder.

        Returns:
            A list of encoded records in the same order as the input mutations.
        """
        with TemporaryDirectory() as folder:
            root = Path(folder)
            structure, mapping, variants = (root / name for name in ("wt.pdb", "map.csv", "mut.txt"))
            atoms = []
            rows = ["ref_pos,struct_resnum,insertion_code\n"]
            for pos, (x, y, z) in enumerate(coordinates, 1):
                number = 10 if pos <= 2 else 10 + pos
                insertion = "A" if pos == 2 else " "
                atoms.append(
                    f"ATOM  {pos:5d}  CA  ALA X{number:4d}{insertion}   "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n"
                )
                rows.append(f"{pos},{number},{insertion.strip()}\n")
            atoms.append("ATOM    201  CA  ALA Y  10       0.500   0.000   1.500  1.00 20.00           C\n")
            structure.write_text("".join(atoms) + "END\n")
            mapping.write_text("".join(rows))
            variants.write_text("".join(f"target {mutation}\n" for mutation in mutations))
            encoder = DynamicsEncoder(variants, structure, mapping, chain_a="X", **options)
            encoder.encode()
        self.assertEqual([r["mutation"] for r in encoder.mutations], mutations)
        return encoder.mutations

    def test_full_spectrum_against_pseudoinverse(self):
        """Check the 7 and 15 Å cutoffs using all nonzero modes.

        DFI includes self-responses. Both directional PRS profiles exclude them.
        """
        coords = [(5*x, 3.5*y, 3*z) for x, y, z in product(range(4), range(3), range(2))]
        coords[-1] = (16.7, 6.4, 3.9)
        mutations = [f"A{i}V" for i in range(1, 25)] + ["A2G", "G2V", "A42G"]
        records = self.encode(coords, mutations)
        values = np.array([[record[key] for key in _KEYS] for record in records])

        # Independent NumPy reference: Γ = B Bᵀ with a signed incidence column
        # per contact; H uses unit bond vectors instead of signs. The 7/15 Å
        # networks have ranks 23/66. From Γ⁺, normalize diagonal MSF by its mean
        # and sum (Cij/Cii)² by row over its matrix total (including diagonal).
        # For H⁺, normalize squared 3×3 block norms by each diagonal block norm
        # squared, then take off-diagonal column/row means in that order.
        expected = [
            [1.30155378, 0.04152922, 0.04538037, 0.03743652],
            [1.30155378, 0.04152922, 0.04515959, 0.03732610],
            [0.81311510, 0.03808721, 0.01539409, 0.02019643],
            [2.10240635, 0.03765176, 0.06000621, 0.02941234],
        ]
        np.testing.assert_allclose(values[[0, 1, 13, 23]], expected, atol=1e-8, rtol=0)
        self.assertAlmostEqual(values[:24, 0].mean(), 1)
        self.assertAlmostEqual(values[:24, 1].sum(), 1)
        np.testing.assert_array_equal(values[24], values[1])
        self.assertTrue(np.isnan(values[25:]).all())

        masked = self.encode(coords, ["A24V", "A2V"], low_confidence_sites={2})
        np.testing.assert_allclose([masked[0][k] for k in _KEYS], expected[-1], atol=1e-8, rtol=0)
        self.assertTrue(all(np.isnan(masked[1][k]) for k in _KEYS))

    def test_abnormal_zero_modes_only_mask_dependent_features(self):
        """Check that a disconnected GNM or a collinear ANM masks only its own features."""
        cases = [
            ([(0, 0, 0), (8, 0, 0), (0, 8, 0), (0, 0, 8)], [True, True, False, False]),
            ([(0, 0, 0), (4, 0, 0), (8, 0, 0), (12, 0, 0)], [False, False, True, True]),
        ]
        for coords, missing in cases:
            with self.subTest(coords=coords):
                record, = self.encode(coords, ["A1V"])
                np.testing.assert_array_equal(np.isnan([record[k] for k in _KEYS]), missing)
