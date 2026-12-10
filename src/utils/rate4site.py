"""E01: normalized Rate4Site rates for an independent chain A alignment."""

from collections.abc import Sequence
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from src.utils.cdhit import cluster_rows
from src.utils.msa_diversity import select_diverse_rows


_ALPHABET = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY-X", dtype="S1")
_BUNDLED = Path(__file__).resolve().parents[2] / "tools" / "Rate4Site" / "rate4site"


def _select_rows(msa, headers, run_dir, cdhit_executable):
    """Deduplicate covered rows, cluster at 95% identity, and sample representatives.

    Args:
        msa: Encoded alignment with the wild type in row zero.
        headers: Sequence headers in row order, or None to generate row IDs.
        run_dir: Working directory for the CD-HIT inputs and outputs.
        cdhit_executable: Optional path or command name for CD-HIT.

    Returns:
        Up to 150 original row indices, starting with the wild type. Homologs
        must cover at least 80% of the wild type's non-gap positions.
    """
    if headers is None:
        headers = tuple(f"seq{i}" for i in range(len(msa)))
    ids = [(header.split(maxsplit=1) or [""])[0] for header in headers]
    coverage = (msa[:, msa[0] != 20] < 20).mean(axis=1)
    unique = {}

    # WT wins exact duplicates. IDs also determine CD-HIT input order for equal lengths.
    def stable_key(row):
        """Build a reproducible sort key for an alignment row.

        Args:
            row: Zero-based index in the input alignment.

        Returns:
            The sequence ID, full header, and encoded row bytes, in tie-break
            order.
        """
        return ids[row], headers[row], msa[row].tobytes()

    eligible = np.flatnonzero(coverage[1:] >= 0.8) + 1
    for i in [0, *sorted(eligible, key=stable_key)]:
        sequence = msa[i, msa[i] != 20].tobytes()
        unique.setdefault(sequence, i)

    if len(unique) == 1:
        return np.array([0])
    representatives = cluster_rows(msa, list(unique.values()), run_dir, executable=cdhit_executable)
    return select_diverse_rows(msa, sorted(representatives, key=stable_key), max_sequences=150, seed=42)


def calculate_site_rates(
    encoded_msa: np.ndarray,
    *,
    headers: Sequence[str] | None = None,
    min_column_coverage: float = 0.8,
    executable: str | Path | None = None,
    cdhit_executable: str | Path | None = None,
) -> np.ndarray:
    """Fit Rate4Site once, retaining covered sites even when completely conserved.

    Homologs must cover at least 80% of non-gap wild-type positions. Column
    coverage uses the wild type and up to 149 diverse cluster representatives.

    Args:
        encoded_msa: Integer-encoded alignment with the wild type in row zero.
        headers: Optional sequence headers in alignment row order.
        min_column_coverage: Minimum fraction of selected rows with a standard
            residue for a wild-type site to enter the fit.
        executable: Rate4Site path or command name. Defaults to the bundled
            binary when available, then rate4site on PATH.
        cdhit_executable: Optional path or command name for CD-HIT clustering.

    Returns:
        An array of normalized rates in original column order. Lower scores
        indicate slower evolution. Unscored sites and failed fits yield NaN.
    """
    n_rows, width = encoded_msa.shape
    scores = np.full(width, np.nan)
    if not n_rows or not (encoded_msa[0] < 20).any():
        return scores
    query = encoded_msa[0]
    if executable is None:
        executable = _BUNDLED if _BUNDLED.is_file() else "rate4site"
    elif Path(executable).is_file():
        executable = Path(executable).resolve()

    with TemporaryDirectory(prefix="rate4site-") as directory:
        run_dir = Path(directory)
        try:
            rows = _select_rows(encoded_msa, headers, run_dir, cdhit_executable)
            alignment = encoded_msa[rows]
            coverage = (alignment < 20).mean(axis=0)
            columns = np.flatnonzero((query < 20) & (coverage >= min_column_coverage))
            alignment = alignment[:, columns]
            informative = (alignment < 20).any(axis=1)
            if len(columns) < 2 or informative.sum() < 2:
                return scores

            with (run_dir / "alignment.fasta").open("wb") as fasta:
                for row, sequence in zip(rows[informative], alignment[informative]):
                    fasta.write(f">seq{row}\n".encode() + _ALPHABET[sequence].tobytes() + b"\n")
            command = [str(executable), "-s", "alignment.fasta", "-a", "seq0", "-zn", "-Mj", "-ib",
                       "-o", "normalized.txt"]
            subprocess.run(command, cwd=run_dir, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            with (run_dir / "normalized.txt").open() as rates:
                for line in rates:
                    fields = line.split()
                    if fields and fields[0].isdecimal():
                        pos, residue, score = fields[:3]
                        col = columns[int(pos) - 1]
                        if residue == _ALPHABET[query[col]].decode():
                            scores[col] = float(score)
        except (OSError, subprocess.CalledProcessError, ValueError):
            return np.full(width, np.nan)
    return scores
