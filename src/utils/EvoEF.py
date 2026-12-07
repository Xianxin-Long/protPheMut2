"""Build and score the paired mutant and wild-type structures produced by EvoEF."""

import math
import os
from pathlib import Path
import re
import shutil
import subprocess

from Bio.Data.PDBData import protein_letters_3to1

from src.utils.energy_structure import missing_heavy_atoms


_PROGRAM = "EvoEF.exe" if os.name == "nt" else "EvoEF"
_BUNDLED = Path(__file__).resolve().parents[2] / "tools" / "EvoEF" / _PROGRAM
_LIBRARY_FILES = ("param_charmm19_lk_ref2015.prm", "top_polh19_prot.inp", "rotlib984.txt")
_SUBSTITUTION = re.compile(
    r"([ACDEFGHIKLMNPQRSTVWY])([A-Za-z0-9])([1-9][0-9]{0,3})([ACDEFGHIKLMNPQRSTVWY])"
)


def _inventory(pdb, site=None):
    """Read residue identities and the atoms at the requested tool chain and number."""
    residues, atoms = {}, set()
    with pdb.open(encoding="ascii") as stream:
        for line in stream:
            if not line.startswith("ATOM  "):
                continue
            if len(line.rstrip("\r\n")) < 54:
                raise ValueError(f"Incomplete ATOM record in {pdb}")
            address = (line[21], int(line[22:26]))
            aa = protein_letters_3to1.get(line[17:20])
            if aa is None or residues.setdefault(address, aa) != aa:
                raise ValueError(f"Invalid residue at {address} in {pdb}")
            if address == site:
                if not all(math.isfinite(float(line[start:start + 8])) for start in (30, 38, 46)):
                    raise ValueError(f"Invalid coordinates at {address} in {pdb}")
                atoms.add(line[12:16].strip())
    if not residues:
        raise ValueError(f"No protein residues in {pdb}")
    return residues, atoms


class EvoEF:
    """Run the bundled EvoEF or an explicit installation with its adjacent library."""

    def __init__(self, executable: str | Path | None = None) -> None:
        command = executable or (_BUNDLED if _BUNDLED.is_file() else _PROGRAM)
        self.executable = Path(shutil.which(str(command)) or command).resolve()
        probe = subprocess.run([self.executable, "--version"], capture_output=True,
                               text=True, check=True)
        version = re.search(r"\(EvoEF\) version ([\d.]+)", probe.stdout)
        if version is None:
            raise ValueError(f"Unrecognized EvoEF executable: {self.executable}")
        for name in _LIBRARY_FILES:
            resource = self.executable.parent / "library" / name
            if not resource.is_file():
                raise FileNotFoundError(f"Missing EvoEF resource: {resource}")
        self.metadata = {"version": version[1], "executable": str(self.executable)}

    def _run(self, folder, command, pdb, *options):
        """Save the command output alongside the generated models and scores."""
        log = folder / f"{command}_{pdb.stem}.log"
        args = [self.executable, f"--command={command}", f"--pdb={os.path.relpath(pdb, folder)}", *options]
        with log.open("wb") as stream:
            subprocess.run(args, cwd=folder, stdout=stream, stderr=subprocess.STDOUT, check=True)
        return log

    def repair(self, folder: Path) -> Path:
        """Repair input.pdb once for this branch and verify the residue mapping."""
        pdb = folder / "input.pdb"
        self._run(folder, "RepairStructure", pdb)
        repaired = folder / "input_Repair.pdb"
        if _inventory(repaired)[0] != _inventory(pdb)[0]:
            raise ValueError(f"Residue inventory changed during repair of {pdb}")
        return repaired

    def score(self, pdb: Path, *, binding: bool, groups: tuple[str, str]) -> float:
        """Read the unique finite Total from a stability or split binding calculation."""
        command = "ComputeBinding" if binding else "ComputeStability"
        options = [f"--split={','.join(groups)}"] if binding else []
        log = self._run(pdb.parent, command, pdb, *options)
        totals = re.findall(r"^Total[ \t]*=[ \t]*(\S+)[ \t]*$", log.read_text(), re.MULTILINE)
        if len(totals) != 1 or not math.isfinite(value := float(totals[0])):
            raise ValueError(f"Expected one finite Total in {log}")
        return value

    def model(self, folder: Path, repaired: Path, substitution: str, *, binding: bool,
              groups: tuple[str, str]) -> list[dict]:
        """Build one matched pair and compute its mutant-minus-WT energy difference."""
        match = _SUBSTITUTION.fullmatch(substitution)
        if match is None:
            raise ValueError(f"Invalid single substitution: {substitution}")
        wt, chain, number, mut = match.groups()
        site = (chain, int(number))
        expected, _ = _inventory(repaired)
        if expected.get(site) != wt or {ch for ch, _ in expected} != set("".join(groups)):
            raise ValueError(f"Substitution or chain groups do not match {repaired}")

        folder.mkdir(parents=True, exist_ok=True)
        (folder / "individual_list.txt").write_text(f"{substitution};\n", encoding="ascii")
        self._run(folder, "BuildMutant", repaired, "--mutant_file=individual_list.txt")
        stem = f"{repaired.stem}_Model_0001"
        wt_pdb, mut_pdb = folder / f"{stem}_WT.pdb", folder / f"{stem}.pdb"
        for pdb, aa in ((wt_pdb, wt), (mut_pdb, mut)):
            observed, atoms = _inventory(pdb, site)
            expected[site] = aa
            if observed != expected or missing_heavy_atoms(aa, atoms):
                raise ValueError(f"Incomplete or mismatched model: {pdb}")

        row = {"run": 0, "wt": wt_pdb.name, "mut": mut_pdb.name, "delta": None}
        for field, pdb in (("wt_energy", wt_pdb), ("mut_energy", mut_pdb)):
            try:
                row[field] = self.score(pdb, binding=binding, groups=groups)
            except (OSError, ValueError, subprocess.SubprocessError):
                row[field] = None
        if row["wt_energy"] is not None and row["mut_energy"] is not None:
            row["delta"] = round(row["mut_energy"] - row["wt_energy"], 2)
            row["delta_source"] = "ComputeBinding" if binding else "ComputeStability"
        return [row]
