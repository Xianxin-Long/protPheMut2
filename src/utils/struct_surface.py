"""Read residue areas and DSSP assignments from the selected protein coordinates."""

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
    """Write A.cif / AB.cif and map original A residue IDs to temporary IDs.

    FreeSASA 2.1.2 truncates mmCIF author chains and long residue numbers.
    Give each selected chain compact residue IDs and preserve its coordinates
    as strings; the PDB writer and the default MMCIFIO atom writer round to
    three decimal places. Append B to exactly the atoms written for A.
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


def residue_asa(cif_path: Path, chain_id: str) -> dict[tuple[int, str], float]:
    """Calculate total residue ASA (Å²) with the fixed FreeSASA protocol.

    FreeSASA sees every chain in the file. Only results for chain_id are
    returned, keyed by temporary residue ID. The RSA format reports absolute
    areas to two decimal places.
    """
    bundled = _TOOLS / "freesasa" / "bin" / "freesasa.exe"
    executable = bundled if os.name == "nt" and bundled.is_file() else "freesasa"
    output = subprocess.run(
        [executable, "--lee-richards", "--probe-radius=1.4", "--resolution=20",
         "--radii=protor", "--format=rsa", "--cif", cif_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout
    lines = output.splitlines()
    if "REM  FreeSASA 2.1.2" not in lines:
        raise ValueError("Expected RSA output from FreeSASA 2.1.2")
    # mmCIF author numbers are unpadded; our temporary IDs have no insertion.
    areas = {}
    for line in lines:
        if line.startswith("RES ") and line[8] == chain_id:
            number, area, *_ = line[9:].split()
            areas[int(number), ""] = float(area)
    return areas


def _secondary_structure(code: str) -> str:
    if code in {"H", "G", "I"}:
        return "helix"
    if code in {"E", "B"}:
        return "strand"
    return "coil"


def residue_dssp(cif_path: Path, chain_id: str) -> dict[tuple[int, str], str]:
    """Assign helix, strand or coil using DSSP 4.6.1 on the isolated target."""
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
        raise ValueError("Expected mmCIF output from mkdssp 4.6.1")
    rows = zip(
        result.get("_dssp_struct_summary.label_asym_id", []),
        result.get("_dssp_struct_summary.label_seq_id", []),
        result.get("_dssp_struct_summary.secondary_structure", []),
    )
    return {
        (int(number), ""): _secondary_structure(code)
        for chain, number, code in rows if chain == chain_id and code != "?"
    }
