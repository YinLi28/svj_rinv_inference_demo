"""Convert Delphes ROOT files to CSV inputs for the released rinv models.

This script is a lightweight public entry point extracted from the generation
workflow. It does not run MG5, Pythia, Delphes, training, or mMAOS. It only reads
existing Delphes ROOT files, applies the same photon + dijet event selection,
and writes the event-level features expected by predict/predict_rinv.py.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

LOGGER = logging.getLogger("delphes_to_csv")

ak = None
np = None
pd = None
uproot = None
vector = None

MODEL_FEATURE_COLUMNS = [
    "ph_pt",
    "ph_phi",
    "ph_eta",
    "lead_jet_pt",
    "lead_jet_eta",
    "lead_jet_phi",
    "lead_jet_m",
    "sub_jet_pt",
    "sub_jet_eta",
    "sub_jet_phi",
    "sub_jet_m",
    "MET",
    "met_phi",
]

REQUIRED_BRANCHES = [
    "Jet.PT",
    "Jet.Eta",
    "Jet.Phi",
    "Jet.Mass",
    "Photon.PT",
    "Photon.Eta",
    "Photon.Phi",
    "MissingET.MET",
    "MissingET.Phi",
]

PARTICLE_BRANCHES = [
    "Particle.PID",
    "Particle.Status",
    "Particle.PT",
    "Particle.Eta",
    "Particle.Phi",
    "Particle.Mass",
]


def parse_rinv_real_from_filename(path: Path) -> float:
    """Parse labels such as rinv0p5 from a ROOT file name, if present."""

    match = re.search(r"rinv(\d+)p(\d+)", path.name)
    if not match:
        return float("nan")
    return float(f"{match.group(1)}.{match.group(2)}")


def ensure_dependencies() -> None:
    """Import scientific dependencies only when conversion actually runs."""

    global ak, np, pd, uproot, vector
    if all(module is not None for module in [ak, np, pd, uproot, vector]):
        return

    try:
        import awkward as awkward_module
        import numpy as numpy_module
        import pandas as pandas_module
        import uproot as uproot_module
        import vector as vector_module
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Python package for Delphes conversion. Install the "
            "inference dependencies with:\n"
            "  python -m pip install -r inference_workflow/requirements-inference.txt"
        ) from exc

    ak = awkward_module
    np = numpy_module
    pd = pandas_module
    uproot = uproot_module
    vector = vector_module
    vector.register_awkward()


def require_branches(tree, branches: list[str], root_file: Path) -> None:
    missing = [branch for branch in branches if resolve_branch_name(tree, branch) is None]
    if missing:
        example_keys = ", ".join(map(str, tree.keys()[:40]))
        raise KeyError(
            f"{root_file} is missing required Delphes branches: "
            + ", ".join(missing)
            + "\nFirst available branches: "
            + example_keys
        )


def has_branches(tree, branches: list[str]) -> bool:
    return all(resolve_branch_name(tree, branch) is not None for branch in branches)


def branch_candidates(branch: str) -> list[str]:
    """Return common uproot names for Delphes split branches."""

    if "." not in branch:
        return [branch]
    collection = branch.split(".", 1)[0]
    return [branch, f"{collection}/{branch}"]


def resolve_branch_name(tree, branch: str) -> str | None:
    for candidate in branch_candidates(branch):
        try:
            tree[candidate]
            return candidate
        except KeyError:
            continue
    return None


def read_branch(tree, branch: str):
    resolved = resolve_branch_name(tree, branch)
    if resolved is None:
        raise KeyError(f"Missing branch: {branch}")
    return tree[resolved].array()


def first_or_nan(array):
    return ak.fill_none(ak.firsts(array), np.nan)


def make_vectors(pt, eta, phi, mass):
    return ak.zip(
        {"pt": pt, "eta": eta, "phi": phi, "mass": mass},
        with_name="Momentum4D",
    )


def compute_event_rinv_from_particles(tree):
    """Optional event-level truth label used for signal validation plots."""

    particle_id = read_branch(tree, "Particle.PID")
    particle_status = read_branch(tree, "Particle.Status")
    particle_pt = read_branch(tree, "Particle.PT")
    particle_eta = read_branch(tree, "Particle.Eta")
    particle_phi = read_branch(tree, "Particle.Phi")
    particle_m = read_branch(tree, "Particle.Mass")

    particle_vec = make_vectors(particle_pt, particle_eta, particle_phi, particle_m)

    dark_matter_mask = (np.abs(particle_id) == 51) | (np.abs(particle_id) == 53)
    dark_matter_status = particle_status[dark_matter_mask]
    dark_matter = particle_vec[dark_matter_mask]
    dark_matter_final = dark_matter[dark_matter_status == 1]

    dark_pion_mask = (np.abs(particle_id) == 4900111) | (
        np.abs(particle_id) == 4900211
    )
    dark_pion_status = particle_status[dark_pion_mask]
    dark_pions = particle_vec[dark_pion_mask]
    dark_pions_hadronized = dark_pions[
        (dark_pion_status == 83) | (dark_pion_status == 84)
    ]

    dark_rho_mask = (np.abs(particle_id) == 4900113) | (
        np.abs(particle_id) == 4900213
    )
    dark_rho_status = particle_status[dark_rho_mask]
    dark_rhos = particle_vec[dark_rho_mask]
    dark_rhos_hadronized = dark_rhos[
        (dark_rho_status == 83) | (dark_rho_status == 84)
    ]

    numerator = ak.num(dark_matter_final)
    denominator = (ak.num(dark_pions_hadronized) + ak.num(dark_rhos_hadronized)) * 2
    return ak.where(denominator > 0, numerator / denominator, np.nan)


def calculate_rinv_analytic(met_pt, met_phi, lead_pt, lead_phi, sub_pt, sub_phi):
    """Vectorized two-jet analytic rinv estimate used as an optional diagnostic."""

    met_px = met_pt * np.cos(met_phi)
    met_py = met_pt * np.sin(met_phi)
    lead_px = lead_pt * np.cos(lead_phi)
    lead_py = lead_pt * np.sin(lead_phi)
    sub_px = sub_pt * np.cos(sub_phi)
    sub_py = sub_pt * np.sin(sub_phi)

    det = lead_px * sub_py - lead_py * sub_px
    valid = np.abs(det) > 1e-12

    alpha1 = np.full_like(met_px, np.nan, dtype=float)
    alpha2 = np.full_like(met_px, np.nan, dtype=float)
    alpha1[valid] = (met_px[valid] * sub_py[valid] - met_py[valid] * sub_px[valid]) / det[valid]
    alpha2[valid] = (lead_px[valid] * met_py[valid] - lead_py[valid] * met_px[valid]) / det[valid]

    r1 = np.where(alpha1 >= 0, alpha1 / (1.0 + alpha1), np.nan)
    r2 = np.where(alpha2 >= 0, alpha2 / (1.0 + alpha2), np.nan)
    return np.where(np.isfinite(r1) & np.isfinite(r2), 0.5 * (r1 + r2), np.nan)


def apply_mask(mask, *arrays):
    return tuple(None if array is None else array[mask] for array in arrays)


def convert_root_to_dataframe(
    root_file: Path,
    *,
    tree_name: str = "Delphes",
    photon_pt_cut: float = 150.0,
    min_delta_r_photon_jet: float = 0.4,
    min_delta_phi_jj: float = 0.8,
    min_subjet_pt: float = 25.0,
    max_jet_eta: float = 4.5,
    max_ystar: float = 5.0,
    include_event_rinv: bool = True,
    include_file_rinv_real: bool = True,
    include_analytic: bool = True,
) -> pd.DataFrame:
    ensure_dependencies()

    with uproot.open(root_file) as handle:
        if tree_name not in handle:
            raise KeyError(f"{root_file} does not contain tree '{tree_name}'.")
        tree = handle[tree_name]
        require_branches(tree, REQUIRED_BRANCHES, root_file)

        jet_vec = make_vectors(
            read_branch(tree, "Jet.PT"),
            read_branch(tree, "Jet.Eta"),
            read_branch(tree, "Jet.Phi"),
            read_branch(tree, "Jet.Mass"),
        )
        ph_pt = read_branch(tree, "Photon.PT")
        ph_vec = make_vectors(
            ph_pt,
            read_branch(tree, "Photon.Eta"),
            read_branch(tree, "Photon.Phi"),
            ak.zeros_like(ph_pt),
        )
        met_pt = read_branch(tree, "MissingET.MET")
        met_phi = read_branch(tree, "MissingET.Phi")

        event_rinv = None
        if include_event_rinv and has_branches(tree, PARTICLE_BRANCHES):
            event_rinv = compute_event_rinv_from_particles(tree)
        elif include_event_rinv:
            LOGGER.info(
                "%s has no complete Particle branches; skipping event-level rinv.",
                root_file.name,
            )

    ph_mask = ak.num(ph_vec) >= 1
    ph_vec, jet_vec, met_pt, met_phi, event_rinv = apply_mask(
        ph_mask, ph_vec, jet_vec, met_pt, met_phi, event_rinv
    )

    ph_pt_mask = ph_vec[:, 0].pt > photon_pt_cut
    ph_vec, jet_vec, met_pt, met_phi, event_rinv = apply_mask(
        ph_pt_mask, ph_vec, jet_vec, met_pt, met_phi, event_rinv
    )

    dr_mask = ak.all(jet_vec.deltaR(ph_vec[:, 0]) > min_delta_r_photon_jet, axis=1)
    ph_vec, jet_vec, met_pt, met_phi, event_rinv = apply_mask(
        dr_mask, ph_vec, jet_vec, met_pt, met_phi, event_rinv
    )

    dijet_mask = ak.num(jet_vec) >= 2
    ph_vec, jet_vec, met_pt, met_phi, event_rinv = apply_mask(
        dijet_mask, ph_vec, jet_vec, met_pt, met_phi, event_rinv
    )

    lead_jet = jet_vec[:, 0]
    sub_jet = jet_vec[:, 1]
    topo_mask = (
        (np.abs(sub_jet.deltaphi(lead_jet)) > min_delta_phi_jj)
        & (sub_jet.pt > min_subjet_pt)
        & (np.abs(lead_jet.eta) < max_jet_eta)
        & (np.abs(sub_jet.eta) < max_jet_eta)
        & ((np.abs(lead_jet.rapidity - sub_jet.rapidity) / 2.0) < max_ystar)
    )

    ph_vec, jet_vec, met_pt, met_phi, event_rinv = apply_mask(
        topo_mask, ph_vec, jet_vec, met_pt, met_phi, event_rinv
    )
    lead_jet = jet_vec[:, 0]
    sub_jet = jet_vec[:, 1]

    met_pt_flat = ak.to_numpy(first_or_nan(met_pt))
    met_phi_flat = ak.to_numpy(first_or_nan(met_phi))
    data = {
        "ph_pt": ak.to_numpy(ph_vec[:, 0].pt),
        "ph_phi": ak.to_numpy(ph_vec[:, 0].phi),
        "ph_eta": ak.to_numpy(ph_vec[:, 0].eta),
        "ph_m": ak.to_numpy(ph_vec[:, 0].mass),
        "lead_jet_pt": ak.to_numpy(lead_jet.pt),
        "lead_jet_eta": ak.to_numpy(lead_jet.eta),
        "lead_jet_phi": ak.to_numpy(lead_jet.phi),
        "lead_jet_m": ak.to_numpy(lead_jet.mass),
        "sub_jet_pt": ak.to_numpy(sub_jet.pt),
        "sub_jet_eta": ak.to_numpy(sub_jet.eta),
        "sub_jet_phi": ak.to_numpy(sub_jet.phi),
        "sub_jet_m": ak.to_numpy(sub_jet.mass),
        "MET": met_pt_flat,
        "met_phi": met_phi_flat,
    }

    if include_event_rinv and event_rinv is not None:
        data["rinv"] = ak.to_numpy(event_rinv)

    if include_file_rinv_real:
        data["rinv_real"] = np.full(len(met_pt_flat), parse_rinv_real_from_filename(root_file))

    if include_analytic:
        data["rinv_analytic"] = calculate_rinv_analytic(
            met_pt_flat,
            met_phi_flat,
            data["lead_jet_pt"],
            data["lead_jet_phi"],
            data["sub_jet_pt"],
            data["sub_jet_phi"],
        )

    return pd.DataFrame(data)


def list_root_files(args) -> list[Path]:
    files: list[Path] = []
    if args.input_root:
        files.append(Path(args.input_root).expanduser())
    if args.input_dir:
        files.extend(sorted(Path(args.input_dir).expanduser().glob(args.pattern)))

    unique_files = []
    seen = set()
    for file_path in files:
        resolved = file_path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_files.append(resolved)

    if not unique_files:
        raise FileNotFoundError("No ROOT files were provided or matched.")

    missing = [path for path in unique_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing ROOT file(s): " + ", ".join(map(str, missing)))
    return unique_files


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Delphes ROOT files to CSV files for SVJ rinv inference."
    )
    parser.add_argument("--input-root", default="", help="Single Delphes ROOT file.")
    parser.add_argument("--input-dir", default="", help="Directory containing ROOT files.")
    parser.add_argument("--pattern", default="*.root", help="Glob pattern for --input-dir.")
    parser.add_argument("--output-dir", default="csv_files", help="Directory for CSV outputs.")
    parser.add_argument("--tree-name", default="Delphes", help="Delphes TTree name.")
    parser.add_argument("--photon-pt-cut", type=float, default=150.0)
    parser.add_argument("--min-delta-r-photon-jet", type=float, default=0.4)
    parser.add_argument("--min-delta-phi-jj", type=float, default=0.8)
    parser.add_argument("--min-subjet-pt", type=float, default=25.0)
    parser.add_argument("--max-jet-eta", type=float, default=4.5)
    parser.add_argument("--max-ystar", type=float, default=5.0)
    parser.add_argument("--no-event-rinv", action="store_true")
    parser.add_argument("--no-file-rinv-real", action="store_true")
    parser.add_argument("--no-analytic", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()
    root_files = list_root_files(args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Found %d ROOT file(s).", len(root_files))
    for index, root_file in enumerate(root_files, start=1):
        LOGGER.info("[%d/%d] Converting %s", index, len(root_files), root_file)
        df = convert_root_to_dataframe(
            root_file,
            tree_name=args.tree_name,
            photon_pt_cut=args.photon_pt_cut,
            min_delta_r_photon_jet=args.min_delta_r_photon_jet,
            min_delta_phi_jj=args.min_delta_phi_jj,
            min_subjet_pt=args.min_subjet_pt,
            max_jet_eta=args.max_jet_eta,
            max_ystar=args.max_ystar,
            include_event_rinv=not args.no_event_rinv,
            include_file_rinv_real=not args.no_file_rinv_real,
            include_analytic=not args.no_analytic,
        )
        output_file = output_dir / f"{root_file.stem}.csv"
        df.to_csv(output_file, index=False)
        LOGGER.info("Wrote %s rows to %s", len(df), output_file)

    LOGGER.info("Done. Required model feature columns: %s", ", ".join(MODEL_FEATURE_COLUMNS))


if __name__ == "__main__":
    main()
