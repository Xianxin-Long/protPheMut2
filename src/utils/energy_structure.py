"""Prepare energy calculation inputs and map tool residue IDs to author IDs."""

from itertools import accumulate, pairwise
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase, digits

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.PDB.Chain import Chain
from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.PDB.Model import Model
from Bio.PDB.PDBExceptions import PDBConstructionException

from src.utils.struct_chains import ChainSequence, _protein_chain


_TOOL_CHAINS = ascii_uppercase + ascii_lowercase + digits
_BACKBONE = {"N", "CA", "C", "O"}


def missing_heavy_atoms(aa, atoms):
    """List the heavy atoms missing from a standard residue.

    Args:
        aa: One-letter amino acid code.
        atoms: Atom names present in the experimental or modeled coordinates.

    Returns:
        Missing heavy atom names in alphabetical order.
    """
    required = _BACKBONE.union(residue_atom_bond_state.get(aa, ()))
    if aa != "G":
        required.add("CB")
    return sorted(required.difference(atoms))


def _chain_ends(path):
    """Read explicit TER boundaries from the first PDB model for FoldX numbering.

    Args:
        path: Path to the input PDB file.

    Returns:
        A set of (chain ID, author residue number, insertion code) tuples
        identifying the last atom-bearing residue before each TER record.
    """
    ends = set()
    previous = None
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ATOM  "):
                previous = (line[21:22], int(line[22:26]), line[26:27].strip())
            elif line.startswith("TER") and previous is not None:
                ends.add(previous)
    return ends


def _tool_numbers(residues, author_chain, ends, peptide_break_distance):
    """Assign unique FoldX residue numbers with gaps at peptide breaks.

    Args:
        residues: Nonempty sequence of residues in chain order.
        author_chain: Original chain ID used to match explicit termini.
        ends: Author residue addresses preceding PDB TER records.
        peptide_break_distance: C-to-N distance in angstroms at or above
            which two successive residues are considered disconnected.

    Returns:
        One integer per residue in input order. Numbering is compacted if
        the original spacing would exceed the four-digit PDB field.
    """
    steps = []
    for prev, curr in pairwise(residues):
        end = (author_chain, prev.id[1], prev.id[2].strip()) in ends
        broken = end or "C" not in prev or "N" not in curr or prev["C"] - curr["N"] >= peptide_break_distance
        steps.append(max(curr.id[1] - prev.id[1], 2 if broken else 1))
    numbers = list(accumulate(steps, initial=max(1, residues[0].id[1])))
    if numbers[-1] > 9999:  # Compact long mmCIF author numbers for PDB output.
        numbers = list(accumulate((min(s, 2) for s in steps), initial=1))
    return numbers


def prepare_structure(pdb_path: Path | None, group_a: tuple[str, ...], group_b: tuple[str, ...],
                      folder: Path, residue_map: ChainSequence, peptide_break_distance: float = 1.8):
    """Write FoldX inputs and map eligible target residues to working numbers.

    Args:
        pdb_path: Path to a PDB or mmCIF assembly, or None.
        group_a: Author IDs of the first group, with the target chain first.
        group_b: Author IDs of the partner group. An empty group omits the
            complex input.
        folder: Parent directory of the A and AB input directories.
        residue_map: Query sequence and author residue IDs for the target chain.
        peptide_break_distance: C-to-N distance threshold in angstroms for a
            break between successive residues.

    Returns:
        A pair containing the map from (one-based query position, wild-type
        letter) to FoldX residue number and the two groups' working chain
        strings. Missing or unreadable input yields an empty map and strings.

    Raises:
        ValueError: The residue map does not describe the first chain in group A.
    """
    if pdb_path is None:
        return {}, ("", "")
    if not group_a or group_a[0] != residue_map.chain_id:
        raise ValueError("The residue map must describe the first chain of group A")
    is_cif = pdb_path.suffix.lower() in {".cif", ".mmcif"}
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    try:
        model = next(parser.get_structure("wt", pdb_path).get_models())
        ends = set() if is_cif else _chain_ends(pdb_path)
    except (OSError, ValueError, KeyError, StopIteration, PDBConstructionException):
        return {}, ("", "")

    chain_ids = dict(zip(group_a + group_b, _TOOL_CHAINS))
    groups = tuple("".join(chain_ids[ch] for ch in group) for group in (group_a, group_b))
    sites, selected = {}, {}
    for source, tool_id in chain_ids.items():
        chain = _protein_chain(model, source, tool_id)
        if not chain:
            continue
        residues = list(chain)
        numbers = _tool_numbers(residues, source, ends, peptide_break_distance)
        selected[source] = Chain(tool_id)
        for residue, number in zip(residues, numbers):
            _, author_number, insertion = residue.id
            if source == residue_map.chain_id:
                pos = residue_map.query_position(author_number, insertion.strip())
                aa = protein_letters_3to1[residue.resname]
                if pos is not None and residue_map.sequence[pos - 1] == aa and _BACKBONE.issubset(residue.child_dict):
                    sites[pos, aa] = number
            chain.detach_child(residue.id)
            residue.id = (" ", number, " ")
            selected[source].add(residue)

    if not sites:
        return sites, groups

    branches = {"A": group_a[:1]}
    if group_b and selected.keys() == chain_ids.keys():
        branches["AB"] = group_a + group_b
    writer = PDBIO()
    for branch, chains in branches.items():
        structure = Model(0)
        for source in chains:
            structure.add(selected[source])
        directory = folder / branch
        directory.mkdir(parents=True, exist_ok=True)
        writer.set_structure(structure)
        writer.save(str(directory / "input.pdb"))
    return sites, groups
