"""Generate one CSV row per labeled mutation using all six feature encoders."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(_ROOT))

from src.feature_calc.calc_biophys_feat import BiophysEncoder
from src.feature_calc.calc_dynamics_feat import DynamicsEncoder
from src.feature_calc.calc_energy_feat import EnergyEncoder
from src.feature_calc.calc_evol_feat import EvolEncoder, PairedConstruct
from src.feature_calc.calc_network_feat import NetworkEncoder
from src.feature_calc.calc_struct_feat import StructEncoder
from src.utils.direct_coupling_analysis import DCASettings
from src.utils.feature_schema import FEATURE_IDS
from src.utils.project_config import load_config


def generate_dataset(
    output_prefix: Path, mutations: Path, mapping: Path, wt_structure: Path,
    target_a3m: Path, paired_a3m: Path | None = None, *, config: dict,
) -> Path:
    """Calculate features in mutation file order and write a labeled dataset.

    Args:
        output_prefix: Output path prefix. The CSV extension is appended.
        mutations: Two whitespace-separated columns per row, label then mutation.
        mapping: CSV mapping reference positions to author residue numbers.
        wt_structure: Wild-type PDB or mmCIF containing the configured chains.
        target_a3m: Target-chain search or ColabFold unpaired alignment.
        paired_a3m: Optional two-chain paired alignment for E04.
        config: Feature, chain and tool settings from feature_calc.json.

    Returns:
        Path of the CSV containing mutation, 26 feature columns and label.
    """
    chains = config["chains"]
    evolution = config["evolution"]
    defaults = config["source_defaults"]
    struct = defaults["structure"]
    construct = evolution["paired_construct"]
    dca = DCASettings(
        identity_threshold=defaults["evolution"]["identity_threshold"],
        **defaults["evolution"]["dca"], **evolution["dca"],
    )
    encoders = [
        EvolEncoder.from_a3m(
            mutations, target_a3m, paired_a3m, target_source=evolution["target_source"],
            msa_min_coverage=evolution["msa_min_coverage"],
            reference_positions=evolution["reference_positions"],
            paired_construct=PairedConstruct(**construct) if construct else None,
            verified_pairs=evolution["verified_pairs"], dca_settings=dca,
            alpha=defaults["evolution"]["alpha"],
        ),
        BiophysEncoder(mutations),
        StructEncoder(
            mutations, wt_structure, mapping, **chains,
            contact_radius=struct["contact_radius"],
            excluded_sequence_neighbors=struct["excluded_sequence_neighbors"],
            sasa_probe_radius=struct["sasa_probe_radius"], sasa_resolution=struct["sasa_resolution"],
        ),
        DynamicsEncoder(mutations, wt_structure, mapping, chain_a=chains["chain_a"],
                        **defaults["dynamics"]),
    ]
    for encoder in encoders:
        encoder.encode()

    with TemporaryDirectory(prefix="dataset-foldx-") as run_dir:
        energy = EnergyEncoder(mutations, wt_structure, mapping, **chains, **defaults["foldx"],
                               peptide_break_distance=struct["peptide_break_distance"])
        energy.encode(run_dir=run_dir)
        network = NetworkEncoder(mutations, run_dir, **defaults["network"])
        network.encode()
    encoders.extend((energy, network))

    rows = []
    with Path(mutations).open(encoding="utf-8") as lines:
        for line, *records in zip(lines, *(encoder.mutations for encoder in encoders), strict=True):
            row = {"label": line.split()[0]}
            for record in records:
                row.update(record)
            rows.append(row)

    output = Path(f"{output_prefix}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(rows, columns=["mutation", *FEATURE_IDS, "label"]).to_csv(output, index=False)
    return output


def main() -> None:
    """Parse dataset paths, load the configuration and print the output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_prefix", type=Path, help="Output path without the final .csv")
    parser.add_argument("mutations", type=Path, help="Two-column label and mutation file")
    parser.add_argument("mapping", type=Path, help="Reference-to-structure residue mapping CSV")
    parser.add_argument("wt_structure", type=Path, help="Wild-type PDB or mmCIF")
    parser.add_argument("target_a3m", type=Path, help="Target-chain or ColabFold unpaired A3M")
    parser.add_argument("--paired-a3m", type=Path,
                        help="Two-chain A3M for E04. Set evolution.paired_construct and "
                             "evolution.verified_pairs in the config for this alignment.")
    parser.add_argument("--config", type=Path, default=_ROOT / "config/feature_calc.json",
                        help="Feature configuration JSON (default: config/feature_calc.json)")
    args = parser.parse_args()
    print(generate_dataset(args.output_prefix, args.mutations, args.mapping, args.wt_structure,
                           args.target_a3m, args.paired_a3m, config=load_config(args.config)))


if __name__ == "__main__":
    main()
