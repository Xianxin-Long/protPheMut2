"""Estimate E01 from IQ-TREE's empirical Bayes site rates."""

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
    """Estimate standardized IQ-TREE site rates in a chain A alignment.

    Homologs must cover at least 80% of non-gap wild-type positions. Standard
    wild-type sites with at least 80% coverage qualify, including invariant sites.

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
        query = encoded_msa[0]
        wt_sites = query != 20
        covered = (encoded_msa[:, wt_sites] < 20).sum(axis=1) >= 0.8 * wt_sites.sum()
        covered[0] = True
        alignment = encoded_msa[covered]
        columns = np.flatnonzero((query < 20) & ((alignment < 20).mean(axis=0) >= 0.8))
        if len(alignment) < 3 or len(columns) < 2:
            return scores
        with (run_dir / "alignment.fasta").open("wb") as fasta:
            for i, row in enumerate(alignment):
                fasta.write(f">seq{i}\n".encode() + _RESIDUES[row[columns]].tobytes() + b"\n")
        try:
            subprocess.run(
                [_IQTREE, "-s", "alignment.fasta", "-st", "AA", "-m", "JTT+G4", "--rate",
                 "-keep-ident", "-T", str(num_threads), "--seed", "42", "-pre", "e01", "--quiet"],
                cwd=run_dir, check=True, env={**os.environ, "OMP_NUM_THREADS": str(num_threads)},
            )
        except (OSError, subprocess.CalledProcessError) as error:
            logging.getLogger(__name__).warning("E01 IQ-TREE fit failed: %s", error)
            return scores
        table = pd.read_csv(run_dir / "e01.rate", sep="\t", comment="#")

        table = table[np.isfinite(table["Rate"])]
        rates = table["Rate"].to_numpy()
        if rates.size and rates.max() > rates.min():
            sites = table["Site"].to_numpy() - 1
            scores[columns[sites]] = (rates - rates.mean()) / rates.std()
    return scores
