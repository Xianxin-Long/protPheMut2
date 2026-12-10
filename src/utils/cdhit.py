"""Cluster E01 candidates with CD-HIT and map each cluster back to its MSA rows."""

from collections.abc import Sequence
from pathlib import Path
import subprocess

import numpy as np


_LETTERS = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY-X", dtype="S1")
_BUNDLED = Path(__file__).resolve().parents[2] / "tools" / "cd-hit" / "cd-hit"


def cluster_rows(
    encoded_msa: np.ndarray,
    rows: Sequence[int],
    run_dir: Path,
    *,
    executable: str | Path | None = None,
) -> list[int]:
    """Cluster ungapped sequences at 95% identity with CD-HIT.

    Args:
        encoded_msa: Integer-encoded alignment with the wild type in row zero.
        rows: Deduplicated row indices in stable order, including row zero.
        run_dir: Working directory for the input FASTA and cluster report.
        executable: CD-HIT path or command name. Defaults to the bundled
            binary when available, then cd-hit on PATH.

    Returns:
        One original row index per cluster in report order. Row zero
        represents its cluster even when CD-HIT selected a longer homolog.

    Raises:
        ValueError: A cluster lacks a representative or some input rows are
            absent from the report, as can happen for sequences under five residues.
        subprocess.CalledProcessError: CD-HIT exits with a nonzero status.
    """
    with (run_dir / "cdhit_input.fasta").open("wb") as fasta:
        for row in rows:
            sequence = encoded_msa[row]
            ungapped = _LETTERS[sequence[sequence != 20]].tobytes()
            fasta.write(f">seq{row}\n".encode("ascii") + ungapped + b"\n")

    if executable is None:
        executable = _BUNDLED if _BUNDLED.is_file() else "cd-hit"
    elif Path(executable).is_file():
        executable = Path(executable).resolve()
    command = [
        str(executable), "-i", "cdhit_input.fasta", "-o", "cdhit_reps.fasta",
        "-c", "0.95", "-n", "5", "-l", "4", "-d", "0",
    ]
    subprocess.run(command, cwd=run_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    representatives = []
    n_clustered = 0
    report = (run_dir / "cdhit_reps.fasta.clstr").read_text()
    for block in report.split(">Cluster ")[1:]:
        members = []
        representative = None
        for entry in block.splitlines()[1:]:
            row = int(entry.split(">seq", 1)[1].split("...", 1)[0])
            members.append(row)
            if entry.endswith("*"):
                representative = row
        if representative is None:
            raise ValueError("CD-HIT emitted a cluster without a representative")
        representatives.append(0 if 0 in members else representative)
        n_clustered += len(members)

    # CD-HIT silently drops sequences shorter than its word size (-n 5).
    if n_clustered != len(rows):
        raise ValueError("CD-HIT did not cluster every input row (minimum length: 5 residues)")
    return representatives
