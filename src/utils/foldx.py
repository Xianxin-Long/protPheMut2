"""Run FoldX 5.1 and extract energies from matched mutant and WT models."""

from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
from tempfile import TemporaryDirectory

from Bio.Data.PDBData import protein_letters_3to1

from src.utils.energy_structure import missing_heavy_atoms


_BUNDLED = Path(__file__).resolve().parents[2] / "tools/foldx5/foldx_1_20270131.exe"
_CONDITIONS = ("--temperature=298", "--pH=7", "--ionStrength=0.05", "--water=-IGNORE",
               "--pdbWaters=false", "--pdbIons=false")
_BUILD = ("--numberOfRuns=5", "--moveNeighbours=true", "--out-pdb=true")
_AA = {**protein_letters_3to1, "H1S": "H", "H2S": "H", "H3S": "H"}


def _number(text):
    """An absent or nonfinite FoldX score makes this pair unavailable."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _scores(path, column, groups=None):
    """Index a FoldX table by model name, optionally selecting a chain interaction."""
    scores = {}
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            header = next((line for line in stream if line.startswith("Pdb\t")), "")
            for row in csv.DictReader(stream, fieldnames=header.rstrip().split("\t"), delimiter="\t"):
                if groups and (row.get("Group1"), row.get("Group2")) != groups:
                    continue
                name = PureWindowsPath(row["Pdb"]).name
                scores[name] = None if name in scores else _number(row.get(column))
    return scores


def _model_hash(path, aa, chain, site, chains):
    """Hash a model with the expected chains and complete WT or mutant site."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    observed, atoms = set(), set()
    for line in data.decode("ascii", errors="replace").splitlines():
        if line.startswith("ATOM  "):
            observed.add(line[21])
            if line[21] == chain and line[22:27].strip() == site:
                if _AA.get(line[17:20]) != aa or any(_number(line[i:i + 8]) is None for i in (30, 38, 46)):
                    return None
                atoms.add(line[12:16].strip())
    if observed == chains and not missing_heavy_atoms(aa, atoms):
        return sha256(data).hexdigest()
    return None


def _verified_dif(wt, mut, dif):
    """Raw totals and Dif are independently rounded to six significant digits."""
    if None in (wt, mut, dif):
        return None
    tolerance = sum(0.5 * 10 ** (math.floor(math.log10(abs(x))) - 5) for x in (wt, mut, dif) if x)
    return dif if abs(mut - wt - dif) <= tolerance + 1e-12 else None


def _runs(folder, stem, substitution, binding, groups, recheck=None):
    """Read the five same-run pairs named in PdbList; retain usable pairs individually."""
    pdb_list = (folder / f"PdbList_{stem}.fxout").read_text().splitlines()
    listed = Counter(PureWindowsPath(name).name for name in pdb_list)
    chains = set("".join(groups) if binding else groups[0])
    if not binding:
        raw = _scores(folder / f"Raw_{stem}.fxout", "total energy")
        dif = _scores(folder / f"Dif_{stem}.fxout", "total energy")

    runs = []
    for run in range(5):
        mut = f"{stem}_1_{run}.pdb"
        wt = "WT_" + mut
        row = {"run": run, "wt": wt, "mut": mut, "delta": None}
        runs.append(row)
        for role, name, aa in (("wt", wt, substitution[0]), ("mut", mut, substitution[-1])):
            if listed[name] == 1:
                row[role + "_sha256"] = _model_hash(folder / name, aa, substitution[1],
                                                    substitution[2:-1], chains)
        if not (row.get("wt_sha256") and row.get("mut_sha256")):
            continue

        if binding:
            source = "AnalyseComplex"
            energies = [_scores(folder / f"Interaction_{Path(name).stem}_AC.fxout",
                                "Interaction Energy", groups).get(name) for name in (wt, mut)]
            delta = energies[1] - energies[0] if None not in energies else None
        else:
            source = "Dif"
            energies = (raw.get(wt), raw.get(mut))
            delta = _verified_dif(*energies, dif.get(mut))
            if delta is None and recheck is not None:
                source = "Stability"
                energies = recheck(folder, (wt, mut))
                delta = energies[1] - energies[0] if None not in energies else None
        row.update(wt_energy=energies[0], mut_energy=energies[1], delta=delta)
        if delta is not None:
            row["delta_source"] = source
    return runs


def _relative(path, cwd):
    return Path(os.path.relpath(path, cwd)).as_posix()


class FoldX:
    """Keep command lines, logs, score tables and coordinates in the run directory."""

    def __init__(self, executable: str | Path | None = None) -> None:
        command = executable or (_BUNDLED if os.name == "nt" and _BUNDLED.is_file() else "foldx")
        self.executable = Path(shutil.which(str(command)) or command).resolve()
        with TemporaryDirectory() as cwd:  # FoldX may write resources even on --help.
            probe = subprocess.run([self.executable, "--help"], cwd=cwd, capture_output=True,
                                   text=True, errors="replace", check=True)
        banner = next((line.strip() for line in probe.stdout.splitlines() if "FoldX 5.1 (c)" in line), None)
        if banner is None:
            raise ValueError("This protocol requires FoldX 5.1")
        self.metadata = {"version": "5.1", "version_banner": banner, "executable": str(self.executable),
                         "executable_sha256": sha256(self.executable.read_bytes()).hexdigest(),
                         "conditions": list(_CONDITIONS), "build_options": list(_BUILD)}

    def _command(self, folder, source, cwd, command, options):
        args = [str(self.executable), f"--command={command}", f"--pdb-dir={_relative(source, cwd)}/",
                f"--output-dir={_relative(folder, cwd)}/", *_CONDITIONS, *options]
        (folder / f"{command}.json").write_text(json.dumps({"cwd": str(cwd), "args": args}, indent=2))
        with (folder / f"{command}.log").open("wb") as log:
            # A partial batch can contain valid pairs. Read the artifacts it produced.
            subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)

    def repair(self, folder: Path) -> Path | None:
        cwd = folder.parent / "foldx_resources"
        cwd.mkdir(exist_ok=True)
        self._command(folder, folder, cwd, "RepairPDB", ["--pdb=input.pdb"])
        resources = [cwd / "rotabase.txt", *(cwd / "molecules").rglob("*")]
        self.metadata["resources"] = {path.relative_to(cwd).as_posix(): sha256(path.read_bytes()).hexdigest()
                                      for path in resources if path.is_file()}
        repaired = folder / "input_Repair.pdb"
        return repaired if repaired.is_file() else None

    def _batch(self, folder, source, command, models, options=()):
        cwd = source.parent.parent / "foldx_resources"
        listing = folder / f"{command}_models.txt"
        listing.write_text("\n".join(models) + "\n", encoding="ascii")
        self._command(folder, source, cwd, command, [f"--pdb-list={_relative(listing, cwd)}", *options])

    def _stability(self, folder, names):
        """Recompute totals on the exact two coordinates with disputed Raw/Dif scores."""
        out = folder / "stability" / Path(names[1]).stem
        out.mkdir(parents=True, exist_ok=True)
        self._batch(out, folder, "Stability", names)
        energies = []
        for name in names:
            path = out / f"{Path(name).stem}_0_ST.fxout"
            fields = path.read_text().split("\t") if path.is_file() else []
            matches = len(fields) >= 2 and PureWindowsPath(fields[0]).name == name
            energies.append(_number(fields[1]) if matches else None)
        return energies

    def model(self, folder: Path, repaired: Path, substitution: str, *, binding: bool,
              groups: tuple[str, str]) -> list[dict]:
        """Build five pairs for one substitution and score the selected branch."""
        folder.mkdir(parents=True, exist_ok=True)
        cwd = repaired.parent.parent / "foldx_resources"
        mutations = folder / "individual_list.txt"
        mutations.write_text(substitution + ";\n", encoding="ascii")
        self._command(folder, repaired.parent, cwd, "BuildModel",
                      [f"--pdb={repaired.name}", f"--mutant-file={_relative(mutations, cwd)}", *_BUILD])
        if binding:
            listed = (folder / f"PdbList_{repaired.stem}.fxout").read_text().splitlines()
            names = [PureWindowsPath(entry).name for entry in listed]
            available = [name for name in names if (folder / name).is_file()]
            if available:
                self._batch(folder, folder, "AnalyseComplex", available, [f"--analyseComplexChains={','.join(groups)}"])
        return _runs(folder, repaired.stem, substitution, binding, groups, self._stability)
