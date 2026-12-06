"""Run FoldX 5.1 and extract paired energies for mutant and wild-type models."""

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
    """Parse a finite numeric score from a FoldX table.

    Args:
        text: Score field from the table, or None for a missing field.

    Returns:
        The score as a float, or None for missing, invalid, or nonfinite values.
    """
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _scores(path, column, groups=None):
    """Read a FoldX score column and index its values by model filename.

    Args:
        path: Path to the FoldX output table.
        column: Name of the energy column to read.
        groups: Optional pair of chain groups to match against Group1 and Group2
            in order.

    Returns:
        A dictionary mapping model filenames to scores. Duplicate filenames
        and invalid scores map to None. A missing file yields an empty mapping.
    """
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
    """Hash a model after checking its chains and the heavy atoms at one site.

    Args:
        path: Path to the model PDB file.
        aa: Expected one-letter amino acid code at the target site.
        chain: Tool chain ID of the target site.
        site: PDB residue number and optional insertion code as a string.
        chains: Set of all tool chain IDs expected in the model.

    Returns:
        The hexadecimal SHA-256 digest, or None if the file is absent or the
        expected chains, residue identity, coordinates, or atoms fail validation.
    """
    if not path.is_file():
        return None
    data = path.read_bytes()
    observed, atoms = set(), set()
    for line in data.decode("ascii", errors="replace").splitlines():
        if line.startswith("ATOM  "):
            atom_chain = line[21:22]
            observed.add(atom_chain)
            if atom_chain == chain and line[22:27].strip() == site:
                if _AA.get(line[17:20]) != aa or any(_number(line[i:i + 8]) is None for i in (30, 38, 46)):
                    return None
                atoms.add(line[12:16].strip())
    if observed == chains and not missing_heavy_atoms(aa, atoms):
        return sha256(data).hexdigest()
    return None


def _verified_dif(wt, mut, dif):
    """Check a FoldX energy difference against the independently rounded Raw totals.

    Args:
        wt: Wild-type total energy from the Raw table.
        mut: Mutant total energy from the Raw table.
        dif: Energy difference reported in the Dif table.

    Returns:
        The reported difference if it agrees with mutant minus wild type within
        the six-significant-digit rounding tolerance, otherwise None. Missing
        scores also yield None.
    """
    if None in (wt, mut, dif):
        return None
    tolerance = sum(0.5 * 10 ** (math.floor(math.log10(abs(x))) - 5) for x in (wt, mut, dif) if x)
    return dif if abs(mut - wt - dif) <= tolerance + 1e-12 else None


def _runs(folder, stem, substitution, binding, groups, model_names, recheck=None):
    """Read five same-run model pairs from a FoldX build and score each usable pair.

    Args:
        folder: Directory containing model PDB files and score tables.
        stem: Filename stem of the input PDB used by BuildModel.
        substitution: FoldX substitution string giving the wild type, chain,
            residue position, and mutant.
        binding: Whether to use interaction energies between the two chain
            groups. Otherwise, use total energies.
        groups: Tool chain strings for Group1 and Group2, in that order.
        model_names: Model filenames listed in the BuildModel PdbList.
        recheck: Optional callback taking the directory and a pair of model
            filenames. It recomputes wild-type and mutant total energies in
            that order when the original scores cannot be verified.

    Returns:
        Five records in run order. Usable pairs include model hashes, energies,
        and the source of the difference. An unavailable difference is None.
    """
    listed = Counter(model_names)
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
    """Format a path for FoldX relative to its working directory.

    Args:
        path: Target path to pass to FoldX.
        cwd: Working directory of the FoldX command.

    Returns:
        The relative path as a string with forward slashes.
    """
    return Path(os.path.relpath(path, cwd)).as_posix()


class FoldX:
    """Run structure repair, paired modeling, and energy calculations with FoldX 5.1.

    Attributes:
        executable: Absolute path to the FoldX executable.
        metadata: Version, executable hash, and calculation options. After
            repair, this also includes hashes of the resource files.
    """

    def __init__(self, executable: str | Path | None = None) -> None:
        """Locate FoldX and verify that it reports version 5.1.

        Args:
            executable: Optional program name or path. By default, use the bundled
                Windows executable when available, then look for foldx on PATH.

        Raises:
            FileNotFoundError: The executable cannot be found.
            subprocess.CalledProcessError: The FoldX help command fails.
            ValueError: The help output lacks the expected FoldX 5.1 banner.
        """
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
        """Run a FoldX command and save its arguments in the output directory.

        Args:
            folder: Directory for raw results and the command record.
            source: Directory containing input PDB files.
            cwd: Working directory for the FoldX process.
            command: FoldX command name.
            options: Additional arguments following the fixed calculation settings.
        """
        args = [str(self.executable), f"--command={command}", f"--pdb-dir={_relative(source, cwd)}/",
                f"--output-dir={_relative(folder, cwd)}/", *_CONDITIONS, *options]
        (folder / f"{command}.json").write_text(json.dumps({"cwd": str(cwd), "args": args}, indent=2))
        # A partial batch can contain valid pairs. Read the artifacts it produced.
        subprocess.run(args, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    def repair(self, folder: Path) -> Path | None:
        """Repair input.pdb and record the hashes of the FoldX resource files.

        Args:
            folder: Branch directory containing the input and repair output.

        Returns:
            Path to input_Repair.pdb, or None if the file was not produced.
        """
        cwd = folder.parent / "foldx_resources"
        cwd.mkdir(exist_ok=True)
        self._command(folder, folder, cwd, "RepairPDB", ["--pdb=input.pdb"])
        resources = [cwd / "rotabase.txt", *(cwd / "molecules").rglob("*")]
        self.metadata["resources"] = {path.relative_to(cwd).as_posix(): sha256(path.read_bytes()).hexdigest()
                                      for path in resources if path.is_file()}
        repaired = folder / "input_Repair.pdb"
        return repaired if repaired.is_file() else None

    def _batch(self, folder, source, command, models, options=()):
        """Write a list of models and run a FoldX command on the batch.

        Args:
            folder: Directory for the model list, command record, and score tables.
            source: Directory containing the listed PDB models.
            command: FoldX command name.
            models: PDB model filenames to process.
            options: Additional arguments to pass with the model list.
        """
        cwd = source.parent.parent / "foldx_resources"
        listing = folder / f"{command}_models.txt"
        listing.write_text("\n".join(models) + "\n", encoding="ascii")
        self._command(folder, source, cwd, command, [f"--pdb-list={_relative(listing, cwd)}", *options])

    def _stability(self, folder, names):
        """Recompute total energies on the same coordinates when Raw and Dif disagree.

        Args:
            folder: Directory containing the original paired models.
            names: Wild-type and mutant PDB filenames, in that order.

        Returns:
            Two total energies in input order, with None for an unavailable score.
        """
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
        """Build five model pairs for one substitution and score their energy differences.

        Args:
            folder: Directory for commands, coordinates, and score tables.
            repaired: Path to the repaired input PDB.
            substitution: FoldX string containing the wild type, tool chain ID,
                residue position, and mutant.
            binding: Whether to score changes in chain-group interaction energy.
                Otherwise, verify total energy differences.
            groups: Tool chain strings for Group1 and Group2, in that order.

        Returns:
            Five records with paired model filenames and scores. A record has a
            delta of None when the paired difference is unavailable.

        Raises:
            FileNotFoundError: BuildModel did not produce the required PdbList file.
        """
        folder.mkdir(parents=True, exist_ok=True)
        cwd = repaired.parent.parent / "foldx_resources"
        mutations = folder / "individual_list.txt"
        mutations.write_text(substitution + ";\n", encoding="ascii")
        self._command(folder, repaired.parent, cwd, "BuildModel",
                      [f"--pdb={repaired.name}", f"--mutant-file={_relative(mutations, cwd)}", *_BUILD])
        listed = (folder / f"PdbList_{repaired.stem}.fxout").read_text().splitlines()
        names = [PureWindowsPath(entry).name for entry in listed]
        if binding:
            available = [name for name in names if (folder / name).is_file()]
            if available:
                self._batch(folder, folder, "AnalyseComplex", available, [f"--analyseComplexChains={','.join(groups)}"])
        return _runs(folder, repaired.stem, substitution, binding, groups, names, self._stability)
