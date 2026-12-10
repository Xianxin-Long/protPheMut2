"""Calculate residue solvent accessibility and DSSP assignments from selected atoms."""

from io import StringIO
import os
from pathlib import Path
import subprocess

from Bio.PDB import MMCIFIO
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


_TOOLS = Path(__file__).resolve().parents[2] / "tools"


def write_cif_inputs(
    folder: Path, target: Chain, partner: Chain,
) -> dict[tuple[int, str], tuple[int, str]]:
    """Write A.cif and, for a nonempty partner, AB.cif with matching target atoms.

    Each chain uses consecutive residue IDs to accommodate the chain and residue
    number limits of FreeSASA 2.1.2. Coordinates are written as strings to
    preserve precision, and AB.cif reuses all target atoms written to A.cif.

    Args:
        folder: Directory for the mmCIF inputs.
        target: Chain A with its selected heavy atoms.
        partner: Chain B with its selected heavy atoms. It may be empty.

    Returns:
        A mapping from original target residue IDs to temporary IDs. Each ID is
        a (residue number, insertion code) pair. Temporary numbers start at one
        and have an empty insertion code.
    """
    atom_fields = ("id", "type_symbol", "label_atom_id", "label_comp_id",
                   "label_asym_id", "label_entity_id", "label_seq_id",
                   "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv")
    atoms = {field: [] for field in atom_fields}
    data = {"data_": "wt", "_entry.id": ["wt"]}
    ids = {}
    writer = MMCIFIO()
    for entity, chain in enumerate((target, partner), 1):
        if not chain:
            continue
        chain_id = chain.id
        for position, residue in enumerate(chain, 1):
            if entity == 1:
                ids[residue.id[1], residue.id[2].strip()] = (position, "")
            for atom in residue:
                values = (len(atoms["id"]) + 1, atom.element, atom.name, residue.resname,
                          chain_id, entity, position, *atom.coord, atom.occupancy, atom.bfactor)
                for field, value in zip(atom_fields, values):
                    atoms[field].append(str(value))
        data.update({"_atom_site." + key: values for key, values in atoms.items()})
        for name in ("atom_id", "comp_id", "seq_id", "asym_id"):
            data["_atom_site.auth_" + name] = atoms["label_" + name]
        for field, value in (("group_PDB", "ATOM"), ("label_alt_id", "."),
                             ("pdbx_PDB_ins_code", "?"), ("pdbx_PDB_model_num", "1")):
            data["_atom_site." + field] = [value] * len(atoms["id"])
        for key, value in (("_entity.id", str(entity)), ("_entity.type", "polymer"),
                           ("_struct_asym.id", chain_id), ("_struct_asym.entity_id", str(entity))):
            data.setdefault(key, []).append(value)
        writer.set_dict(data)
        writer.save(str(folder / ("A.cif" if entity == 1 else "AB.cif")))
    return ids


def residue_asa(
    cif_path: Path, chain_id: str, *, sasa_probe_radius: float = 1.4, sasa_resolution: int = 20,
) -> dict[tuple[int, str], float]:
    """Calculate total solvent-accessible area per residue with FreeSASA.

    Args:
        cif_path: Input mmCIF with temporary residue numbering and all chains
            to include in the surface calculation.
        chain_id: Chain whose areas should be returned.
        sasa_probe_radius: Solvent probe radius in angstroms.
        sasa_resolution: Number of slices per atom in the Lee-Richards algorithm.

    Returns:
        Absolute areas keyed by temporary (residue number, empty insertion code)
        pairs. RSA output reports areas in Å² to two decimal places. An
        unexpected FreeSASA version yields an empty dictionary.

    Raises:
        FileNotFoundError: The FreeSASA executable cannot be found.
        subprocess.CalledProcessError: FreeSASA exits unsuccessfully.
        ValueError: A numeric RSA field cannot be parsed.
    """
    bundled = _TOOLS / "freesasa" / "bin" / "freesasa.exe"
    executable = bundled if os.name == "nt" and bundled.is_file() else "freesasa"
    output = subprocess.run(
        [executable, "--lee-richards", "--n-threads=1", f"--probe-radius={sasa_probe_radius}",
         f"--resolution={sasa_resolution}", "--radii=protor", "--format=rsa", "--cif", cif_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout
    lines = output.splitlines()
    if "REM  FreeSASA 2.1.2" not in lines:
        return {}
    # mmCIF author numbers are unpadded; our temporary IDs have no insertion.
    areas = {}
    for line in lines:
        if line.startswith("RES ") and line[8] == chain_id:
            number, area, *_ = line[9:].split()
            areas[int(number), ""] = float(area)
    return areas


def _secondary_structure(code: str) -> str:
    """Group a DSSP code into one of three secondary structure classes.

    Args:
        code: Single-character DSSP secondary structure assignment.

    Returns:
        H, G, and I map to helix. E and B map to strand. Other codes map to coil.
    """
    if code in {"H", "G", "I"}:
        return "helix"
    if code in {"E", "B"}:
        return "strand"
    return "coil"


def residue_dssp(cif_path: Path, chain_id: str) -> dict[tuple[int, str], str]:
    """Assign three-state secondary structure to an isolated chain with DSSP 4.6.1.

    Args:
        cif_path: Input mmCIF with target-chain coordinates and temporary
            residue numbering.
        chain_id: Chain whose assignments should be returned.

    Returns:
        A mapping from temporary (residue number, empty insertion code) pairs
        to helix, strand, or coil. Residues reported as unknown ("?") are
        omitted. An unexpected DSSP version yields an empty dictionary.

    Raises:
        FileNotFoundError: The mkdssp executable cannot be found.
        subprocess.CalledProcessError: mkdssp exits unsuccessfully.
        ValueError: A residue number in the output cannot be parsed.
    """
    chemistry = _TOOLS / "chemistry"
    bundled = chemistry / "Library" / "bin" / "mkdssp.exe"
    executable = "mkdssp"
    env = None
    if os.name == "nt" and bundled.is_file():
        executable = str(bundled)
        env = {**os.environ, "LIBCIFPP_DATA_DIR": str(chemistry / "share" / "libcifpp")}

    output = subprocess.run(
        [executable, "--output-format=mmcif", cif_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        check=True, env=env,
    ).stdout
    result = MMCIF2Dict(StringIO(output))
    versions = dict(zip(result.get("_software.name", []), result.get("_software.version", [])))
    if versions.get("DSSP") != "4.6.1":
        return {}
    rows = zip(
        result.get("_dssp_struct_summary.label_asym_id", []),
        result.get("_dssp_struct_summary.label_seq_id", []),
        result.get("_dssp_struct_summary.secondary_structure", []),
    )
    return {
        (int(number), ""): _secondary_structure(code)
        for chain, number, code in rows if chain == chain_id and code != "?"
    }
