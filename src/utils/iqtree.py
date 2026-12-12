"""Estimate E05 from IQ-TREE's empirical Bayes site rates."""

import logging
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


_IQTREE = Path(__file__).resolve().parents[2] / "tools" / "iqtree" / "iqtree3"
_RESIDUES = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY-X", dtype="S1")


def calculate_site_rates(
    encoded_msa: np.ndarray, *, num_threads: int = 1,
) -> np.ndarray:
    """Estimate standardized IQ-TREE site rates in the filtered target alignment.

    Args:
        encoded_msa: Integer-encoded alignment with the wild type in row zero.
        num_threads: Thread count for IQ-TREE and its OpenMP environment.

    Returns:
        One z-score per original alignment column. Unscored sites, failed
        fits, and alignments with undefined z-scores have NaN values.
    """
    with TemporaryDirectory(prefix="iqtree-") as directory:
        run_dir = Path(directory)
        scores = np.full(encoded_msa.shape[1], np.nan)
        if len(encoded_msa) < 3 or encoded_msa.shape[1] < 2:
            return scores
        with (run_dir / "alignment.fasta").open("wb") as fasta:
            for i, row in enumerate(encoded_msa):
                fasta.write(f">seq{i}\n".encode() + _RESIDUES[row].tobytes() + b"\n")
        try:
            subprocess.run(
                [_IQTREE, "-s", "alignment.fasta", "-st", "AA", "-m", "JTT+G4", "--rate",
                 "-keep-ident", "-T", str(num_threads), "--seed", "42", "-pre", "e05", "--quiet"],
                cwd=run_dir, check=True, env={**os.environ, "OMP_NUM_THREADS": str(num_threads)},
            )
        except (OSError, subprocess.CalledProcessError) as error:
            logging.getLogger(__name__).warning("E05 IQ-TREE fit failed: %s", error)
            return scores
        table = pd.read_csv(run_dir / "e05.rate", sep="\t", comment="#")

        table = table[np.isfinite(table["Rate"])]
        rates = table["Rate"].to_numpy()
        if rates.size and rates.max() > rates.min():
            sites = table["Site"].to_numpy() - 1
            scores[sites] = (rates - rates.mean()) / rates.std()
    return scores
