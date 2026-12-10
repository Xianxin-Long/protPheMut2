"""Run FoldX 5.1 and extract paired energies for mutant and wild-type models."""

from collections import Counter
import csv
from functools import partial
import logging
import math
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import shutil
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

from Bio.Data.PDBData import protein_letters_3to1

from src.utils.energy_structure import missing_heavy_atoms


_TOOLS = Path(__file__).resolve().parents[2] / "tools"
FOLDX_RUNS = 5
_AA = {**protein_letters_3to1, "H1S": "H", "H2S": "H", "H3S": "H"}
_SUBSTITUTION = re.compile(r"[ACDEFGHIKLMNPQRSTVWY][A-Za-z0-9][1-9][0-9]{0,3}[ACDEFGHIKLMNPQRSTVWY]")


def _default_executable():
    """Find the platform-specific FoldX executable.

    Returns:
        A bundled executable path on macOS or Windows when available, or
        the command name "foldx" for lookup on PATH.
    """
    if platform.system() == "Darwin":
        pattern = "foldxMac/foldx_*"
    elif os.name == "nt":
        pattern = "foldx5/foldx*.exe"
    else:
        return "foldx"
    return next((p for p in sorted(_TOOLS.glob(pattern), reverse=True)
                 if p.is_file() and os.access(p, os.X_OK)), "foldx")


def model_pair_names(stem, run):
    """Return the matched filenames for one single-substitution BuildModel run.

    Args:
        stem: Filename stem of the repaired input PDB.
        run: Zero-based FoldX run number.

    Returns:
        A pair of PDB filenames in wild-type, mutant order.
    """
    mutant = f"{stem}_1_{run}.pdb"
    return "WT_" + mutant, mutant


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


def _pdb_residue(line):
    """Read a residue identity from a fixed-width PDB atom record.

    Args:
        line: PDB ATOM record from a FoldX structure.

    Returns:
        The chain, residue number and insertion-code field together with the
        residue name, normalized for FoldX histidine protonation states.
    """
    name = line[17:20]
    return line[21:27], _AA.get(name, name)


def _inventory(path):
    """Read the canonical residue identities at all PDB atom addresses.

    Args:
        path: PDB file to inspect.

    Returns:
        A set of (residue address, residue identity) pairs from ATOM records.
    """
    with path.open(encoding="ascii", errors="replace") as stream:
        return {_pdb_residue(line) for line in stream if line.startswith("ATOM  ")}


def _valid_model(path, aa, substitution, expected):
    """Validate a modeled substitution against the repaired WT residue inventory.

    Args:
        path: Path to the model PDB file.
        aa: Expected one-letter amino acid code at the target site.
        substitution: FoldX single-site substitution for this model pair.
        expected: Residue addresses and identities of the repaired branch.

    Returns:
        Whether the file contains the expected residue inventory and the
        target residue has finite coordinates and all required heavy atoms.
    """
    if not path.is_file():
        return False
    observed, atoms = set(), set()
    chain, site = substitution[1], substitution[2:-1]
    with path.open(encoding="ascii", errors="replace") as stream:
        for line in stream:
            if not line.startswith("ATOM  "):
                continue
            address, residue = _pdb_residue(line)
            if address[:1] == chain and address[1:].strip() == site:
                if residue != aa or any(_number(line[i:i + 8]) is None for i in (30, 38, 46)):
                    return False
                atoms.add(line[12:16].strip())
                residue = substitution[0]  # Compare both models to the repaired WT.
            observed.add((address, residue))
    return observed == expected and not missing_heavy_atoms(aa, atoms)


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


def _paired_delta(folder, repaired, substitution, groups, model_names, recheck, number_of_runs):
    """Average energy differences across the verified mutant and wild-type pairs.

    Args:
        folder: Directory containing the models and FoldX energy tables.
        repaired: Repaired wild-type PDB used to verify each model.
        substitution: Single-site substitution in FoldX notation.
        groups: Two strings of working chain IDs. A nonempty second group
            selects interaction energy for that pair of groups.
        model_names: Filenames listed by BuildModel for this substitution.
        recheck: Callable that recalculates the two stability energies from
            the model coordinates if the reported energies cannot be verified.
        number_of_runs: Number of wild-type and mutant pairs required.

    Returns:
        Mean mutant-minus-wild-type energy in kcal/mol, or None if any
        required pair or score cannot be verified.
    """
    stem = repaired.stem
    listed = Counter(model_names)
    expected = _inventory(repaired)
    if {address[:1] for address, _ in expected} != set("".join(groups)):
        return None
    if groups[1]:
        # FoldX can write one interaction table per PDB or one table for the batch.
        interaction = {}
        for path in folder.glob("Interaction_*_AC.fxout"):
            for name, value in _scores(path, "Interaction Energy", groups).items():
                interaction[name] = None if name in interaction else value
    else:
        raw = _scores(folder / f"Raw_{stem}.fxout", "total energy")
        dif = _scores(folder / f"Dif_{stem}.fxout", "total energy")

    deltas = []
    for run in range(number_of_runs):
        wt, mut = model_pair_names(stem, run)
        if number_of_runs == 1 and f"{stem}_1.pdb" in listed:
            mut = f"{stem}_1.pdb"
            wt = f"WT_{mut}"
        if listed[wt] != 1 or listed[mut] != 1:
            return None
        if not (_valid_model(folder / wt, substitution[0], substitution, expected)
                and _valid_model(folder / mut, substitution[-1], substitution, expected)):
            return None

        if groups[1]:
            wt_energy, mut_energy = interaction.get(wt), interaction.get(mut)
            delta = mut_energy - wt_energy if None not in (wt_energy, mut_energy) else None
        else:
            delta = _verified_dif(raw.get(wt), raw.get(mut), dif.get(mut))
            if delta is None:
                wt_energy, mut_energy = recheck(folder, (wt, mut))
                delta = mut_energy - wt_energy if None not in (wt_energy, mut_energy) else None
        if delta is None:
            return None
        deltas.append(delta)
    return mean(deltas) if deltas else None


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
        executable: Resolved path to the FoldX binary.
        number_of_runs: Required number of model pairs per substitution.
        conditions: Command-line options for the shared calculation conditions.
        build_options: BuildModel options for repeated paired modeling.
    """

    def __init__(self, executable: str | Path | None = None, *, number_of_runs: int = FOLDX_RUNS,
                 temperature_kelvin: float = 298, pH: float = 7, ion_strength: float = 0.05) -> None:
        """Locate FoldX and verify that it reports version 5.1.

        Args:
            executable: Optional program name or path. Defaults to a platform-specific
                bundled executable when available, then foldx on PATH.
            number_of_runs: Number of BuildModel pairs per substitution.
            temperature_kelvin: Calculation temperature in kelvin.
            pH: Solution pH.
            ion_strength: Solution ionic strength in molar units.

        Raises:
            FileNotFoundError: The executable cannot be found.
            subprocess.CalledProcessError: The FoldX help command fails.
            ValueError: The help output lacks the expected FoldX 5.1 banner.
        """
        command = executable or _default_executable()
        self.executable = Path(shutil.which(str(command)) or command).resolve()
        with TemporaryDirectory() as cwd:  # FoldX may write resources even on --help.
            probe = subprocess.run([self.executable, "--help"], cwd=cwd, capture_output=True,
                                   text=True, errors="replace", check=True)
        if "FoldX 5.1 (c)" not in probe.stdout:
            raise ValueError("This protocol requires FoldX 5.1")
        self.number_of_runs = number_of_runs
        self.conditions = [f"--temperature={temperature_kelvin}", f"--pH={pH}",
                           f"--ionStrength={ion_strength}", "--water=-IGNORE",
                           "--pdbWaters=false", "--pdbIons=false"]
        self.build_options = [f"--numberOfRuns={number_of_runs}", "--moveNeighbours=true", "--out-pdb=true"]

    def _command(self, folder, source, cwd, command, options):
        """Run a FoldX command and log a warning if it exits with an error.

        A nonzero exit can still leave usable paired results.

        Args:
            folder: Directory for output files.
            source: Directory containing the input PDB files.
            cwd: Working directory for the FoldX process.
            command: FoldX operation name, such as RepairPDB.
            options: Command-specific arguments appended to the shared settings.
        """
        args = [str(self.executable), f"--command={command}", f"--pdb-dir={_relative(source, cwd)}/",
                f"--output-dir={_relative(folder, cwd)}/", *self.conditions, *options]
        result = subprocess.run(args, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, errors="replace")
        if result.returncode:
            logging.getLogger(__name__).warning("FoldX %s exited with %d: %s", command, result.returncode,
                                                result.stderr.strip())

    def repair(self, folder: Path) -> Path:
        """Repair input.pdb and verify the canonical residue inventory.

        Args:
            folder: Branch directory containing the input and repair output.

        Returns:
            Path to the verified input_Repair.pdb.

        Raises:
            FileNotFoundError: An input or expected repaired PDB is missing.
            ValueError: The repaired residue inventory is empty or differs
                from that of the input.
        """
        cwd = folder.parent / "foldx_resources"
        if not cwd.exists():
            cwd.mkdir()
            # Use this installation's resources in a writable, run-local directory.
            # FoldX 5.1 can generate the files when the executable is standalone.
            source = self.executable.parent
            if (source / "rotabase.txt").is_file():
                shutil.copyfile(source / "rotabase.txt", cwd / "rotabase.txt")
            if (source / "molecules").is_dir():
                shutil.copytree(source / "molecules", cwd / "molecules", copy_function=shutil.copyfile)
        self._command(folder, folder, cwd, "RepairPDB", ["--pdb=input.pdb"])
        repaired = folder / "input_Repair.pdb"
        residues = _inventory(repaired)
        if not residues or residues != _inventory(folder / "input.pdb"):
            raise ValueError(f"FoldX repair changed the residue inventory in {repaired}")
        return repaired

    def _batch(self, folder, source, cwd, command, models, options=()):
        """Write a list of models and run a FoldX command on the batch.

        Args:
            folder: Directory for the model list and score tables.
            source: Directory containing the listed PDB models.
            cwd: FoldX working directory for this worker.
            command: FoldX command name.
            models: PDB model filenames to process.
            options: Additional arguments to pass with the model list.
        """
        listing = folder / f"{command}_models.txt"
        listing.write_text("\n".join(models) + "\n", encoding="ascii")
        self._command(folder, source, cwd, command, [f"--pdb-list={_relative(listing, cwd)}", *options])

    def _stability(self, folder, names, *, cwd):
        """Recompute total energies on the same coordinates when Raw and Dif disagree.

        Args:
            folder: Directory containing the original paired models.
            names: Wild-type and mutant PDB filenames, in that order.
            cwd: FoldX working directory used to build these models.

        Returns:
            Two total energies in input order, with None for an unavailable score.
        """
        out = folder / "stability" / Path(names[1]).stem
        out.mkdir(parents=True, exist_ok=True)
        self._batch(out, folder, cwd, "Stability", names)
        energies = []
        for name in names:
            path = out / f"{Path(name).stem}_0_ST.fxout"
            fields = path.read_text().split("\t") if path.is_file() else []
            matches = len(fields) >= 2 and PureWindowsPath(fields[0]).name == name
            energies.append(_number(fields[1]) if matches else None)
        return energies

    def model(self, folder: Path, repaired: Path, substitution: str, *,
              groups: tuple[str, str], cwd: Path | None = None) -> float | None:
        """Build the configured model pairs and score their energy differences.

        Args:
            folder: Directory for commands, coordinates, and score tables.
            repaired: Path to the repaired input PDB.
            substitution: FoldX string containing the wild type, tool chain ID,
                residue position, and mutant.
            groups: Tool chain strings for Group1 and Group2, in that order.
            cwd: Private worker directory. Omit to reuse the repair directory's resources.

        Returns:
            Mean interaction (two groups) or stability (one group) difference
            in kcal/mol, or None if any required model pair is unavailable.

        Raises:
            FileNotFoundError: BuildModel did not produce the required PdbList file.
            ValueError: The substitution is not in single-site FoldX notation.
        """
        if _SUBSTITUTION.fullmatch(substitution) is None:
            raise ValueError(f"Invalid FoldX substitution: {substitution}")
        folder.mkdir(parents=True, exist_ok=True)
        resources = repaired.parent.parent / "foldx_resources"
        if cwd is None:
            cwd = resources
        elif not cwd.exists():
            shutil.copytree(resources, cwd)
        mutations = folder / "individual_list.txt"
        mutations.write_text(substitution + ";\n", encoding="ascii")
        self._command(folder, repaired.parent, cwd, "BuildModel",
                      [f"--pdb={repaired.name}", f"--mutant-file={_relative(mutations, cwd)}", *self.build_options])
        listed = (folder / f"PdbList_{repaired.stem}.fxout").read_text().splitlines()
        names = [PureWindowsPath(entry).name for entry in listed]
        if groups[1]:
            available = [name for name in names if (folder / name).is_file()]
            if available:
                self._batch(folder, folder, cwd, "AnalyseComplex", available, [f"--analyseComplexChains={','.join(groups)}"])
        return _paired_delta(folder, repaired, substitution, groups, names,
                             partial(self._stability, cwd=cwd), self.number_of_runs)
