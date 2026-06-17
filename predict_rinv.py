"""Apply a released SVJ rinv regression model to CSV files.

This is the public, inference-only prediction entry point. It does not contain
the training workflow. Users only need:

  1. one or more CSV files from delphes_to_csv.py,
  2. a released model_full.pt file,
  3. the matching scaler.save file.

Example:

  python predict_rinv.py \
    --input-dir csv_files \
    --model-path /path/to/model/pt500/sig/model_full.pt \
    --scaler-path /path/to/model/pt500/sig/scaler.save \
    --output-dir predicted_csv \
    --mode-tag pt500_sig
"""

from __future__ import annotations

import argparse
import pickle
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "PyTorch is required for prediction. Install torch in the active "
        "Python environment before running this script."
    ) from exc


MODEL_INPUT_COLUMNS = [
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

DROP_IF_PRESENT = ["rinv", "rinv_real", "rinv_analytic", "rinv_analytic2", "mMAOS", "ph_m"]


class FlexibleNet(nn.Module):
    """Network class kept here so full torch model files can be loaded."""

    def __init__(self, input_dim, hidden_dims, dropout_p=0.3):
        super().__init__()
        layers = [
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_p),
        ]
        for i in range(1, len(hidden_dims)):
            layers.extend(
                [
                    nn.Linear(hidden_dims[i - 1], hidden_dims[i]),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                ]
            )
        layers.append(nn.Linear(hidden_dims[-1], 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class PhysicsScaler_v5:
    """Scaler class compatible with the released scaler.save files."""

    def __init__(self, eps=1e-8):
        self.eps = eps
        self.pt_cols = ["ph_pt", "sub_jet_pt", "MET"]
        self.mass_cols = ["lead_jet_m", "sub_jet_m"]
        self.phi_cols = ["ph_phi", "lead_jet_phi", "sub_jet_phi", "met_phi"]
        self.eta_cols = ["ph_eta", "lead_jet_eta", "sub_jet_eta"]
        self.to_drop = []
        self.scalers = {}
        self.feature_order_ = None

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self._physical_normalize(df.copy())

        for col, scaler in self.scalers.items():
            if col in out.columns:
                out[col] = scaler.transform(out[col].values.reshape(-1, 1))

        if self.feature_order_ is not None:
            out = out.reindex(columns=self.feature_order_, fill_value=0)

        return out

    def _physical_normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        for col in self.to_drop:
            if col in out.columns:
                out.drop(columns=[col], inplace=True)

        if "lead_jet_pt" not in out.columns:
            raise ValueError("Missing required column: lead_jet_pt")

        lead_pt = out["lead_jet_pt"].astype(float).replace(0, self.eps).values

        for col in self.pt_cols + self.mass_cols:
            if col in out.columns:
                out[col] = out[col].astype(float).values / lead_pt

        out.drop(columns=["lead_jet_pt"], inplace=True)

        for col in self.phi_cols + self.eta_cols:
            if col in out.columns:
                out[col] = out[col].astype(float).fillna(0.0)

        if np.any(lead_pt < 1.0):
            print(
                "[WARN] Some lead_jet_pt values are < 1 GeV; "
                "normalization may amplify noise."
            )

        return out


def register_model_compatibility() -> None:
    """Register class names used when old full-model .pt files were saved."""

    scaler_module = types.ModuleType("scaler_E9")
    scaler_module.FlexibleNet = FlexibleNet
    scaler_module.PhysicsScaler_v5 = PhysicsScaler_v5
    sys.modules.setdefault("scaler_E9", scaler_module)


def resolve_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} not found: {path}")


def choose_device(device_name: str) -> str:
    if device_name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device_name


def load_scaler(path: Path):
    """Load scaler.save from joblib, pickle, or torch serialization."""

    errors = []
    for loader_name, loader in [
        ("joblib", joblib.load),
        ("pickle", lambda p: pickle.load(open(p, "rb"))),
        ("torch", lambda p: torch.load(p, map_location="cpu", weights_only=False)),
    ]:
        try:
            loaded = loader(path)
            break
        except Exception as exc:
            errors.append(f"{loader_name}: {exc}")
    else:
        raise RuntimeError(f"Could not load scaler {path}:\n" + "\n".join(errors))

    if hasattr(loaded, "transform"):
        return loaded

    if isinstance(loaded, dict):
        for key in ["scaler", "standard_scaler", "sc"]:
            if key in loaded and hasattr(loaded[key], "transform"):
                return loaded[key]

        if {"to_drop", "scalers", "feature_order_"}.issubset(loaded.keys()):
            scaler = PhysicsScaler_v5()
            scaler.to_drop = loaded.get("to_drop", [])
            scaler.scalers = loaded.get("scalers", {})
            scaler.feature_order_ = loaded.get("feature_order_", None)
            return scaler

    raise ValueError(f"Unrecognized scaler format: {path}")


def load_model(path: Path, device: str):
    model = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"Expected a full torch.nn.Module in {path}. "
            "Use the released model_full.pt file."
        )
    return model.to(device)


def collect_input_csvs(input_csv: str, input_dir: str, pattern: str) -> list[Path]:
    files: list[Path] = []

    if input_csv:
        csv_path = resolve_path(input_csv)
        if csv_path.is_dir():
            files.extend(sorted(csv_path.glob(pattern)))
        else:
            files.append(csv_path)

    if input_dir:
        folder = resolve_path(input_dir)
        require_dir(folder, "input_dir")
        files.extend(sorted(folder.glob(pattern)))

    unique_files = []
    seen = set()
    for file_path in files:
        resolved = file_path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_files.append(resolved)

    if not unique_files:
        raise FileNotFoundError(
            "No input CSV files were provided or matched. Use --input-csv or --input-dir."
        )

    for file_path in unique_files:
        require_file(file_path, "input CSV")

    return unique_files


def default_output_path(csv_path: Path, mode_tag: str, output_dir: Path | None) -> Path:
    output_name = f"{csv_path.stem}_{mode_tag}_with_pred.csv"
    if output_dir is not None:
        return output_dir / output_name
    return csv_path.with_name(output_name)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()
    for col in DROP_IF_PRESENT:
        if col in features.columns:
            features.drop(columns=[col], inplace=True)

    missing = [col for col in MODEL_INPUT_COLUMNS if col not in features.columns]
    if missing:
        raise KeyError(
            "Input CSV is missing required model feature columns: "
            + ", ".join(missing)
        )

    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return features


def calculate_alpha_system(px_miss, py_miss, px1, py1, px2, py2):
    matrix = np.array([[px1, px2], [py1, py2]])
    vector = np.array([px_miss, py_miss])
    try:
        return np.linalg.solve(matrix, vector)
    except np.linalg.LinAlgError:
        return np.nan, np.nan


def add_rinv_analytic2(df_out: pd.DataFrame) -> None:
    required = [
        "MET",
        "met_phi",
        "lead_jet_pt",
        "lead_jet_phi",
        "sub_jet_pt",
        "sub_jet_phi",
    ]
    if not all(col in df_out.columns for col in required):
        df_out["rinv_analytic2"] = np.nan
        return

    met_px = df_out["MET"].values * np.cos(df_out["met_phi"].values)
    met_py = df_out["MET"].values * np.sin(df_out["met_phi"].values)
    lead_px = df_out["lead_jet_pt"].values * np.cos(df_out["lead_jet_phi"].values)
    lead_py = df_out["lead_jet_pt"].values * np.sin(df_out["lead_jet_phi"].values)
    sub_px = df_out["sub_jet_pt"].values * np.cos(df_out["sub_jet_phi"].values)
    sub_py = df_out["sub_jet_pt"].values * np.sin(df_out["sub_jet_phi"].values)

    rinv_values = []
    for i in range(len(df_out)):
        alpha1, alpha2 = calculate_alpha_system(
            met_px[i], met_py[i], lead_px[i], lead_py[i], sub_px[i], sub_py[i]
        )
        if np.isnan(alpha1) or np.isnan(alpha2):
            rinv_values.append(np.nan)
            continue
        r1 = alpha1 / (1.0 + alpha1) if alpha1 >= 0 else np.nan
        r2 = alpha2 / (1.0 + alpha2) if alpha2 >= 0 else np.nan
        rinv_values.append(0.5 * (r1 + r2) if np.isfinite(r1) and np.isfinite(r2) else np.nan)

    df_out["rinv_analytic2"] = rinv_values


def predict_one_csv(model, scaler, csv_path: Path, output_path: Path, device: str) -> None:
    original = pd.read_csv(csv_path)
    features = prepare_features(original)

    x_scaled = scaler.transform(features)
    x_scaled = np.asarray(x_scaled, dtype=np.float32)
    x_scaled = np.nan_to_num(x_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        y_pred = model(x_tensor).detach().cpu().numpy().reshape(-1)

    output = original.copy()
    output["rinv_pred"] = y_pred
    add_rinv_analytic2(output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"[INFO] {csv_path.name}: {len(output)} events -> {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply a released SVJ rinv regression model to CSV files."
    )
    parser.add_argument("--input-csv", default="", help="Single input CSV file.")
    parser.add_argument("--input-dir", default="", help="Directory of input CSV files.")
    parser.add_argument("--input-pattern", default="*.csv", help="Glob pattern for --input-dir.")
    parser.add_argument("--model-path", default="", help="Path to model_full.pt.")
    parser.add_argument("--scaler-path", default="", help="Path to scaler.save.")
    parser.add_argument(
        "--model-dir",
        default="",
        help="Folder containing model_full.pt and scaler.save. Overrides empty model/scaler paths.",
    )
    parser.add_argument("--output-csv", default="", help="Output path for single-file mode.")
    parser.add_argument("--output-dir", default="", help="Output directory for batch mode.")
    parser.add_argument("--mode-tag", default="rinv_model", help="Label used in output file names.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main() -> None:
    register_model_compatibility()
    args = parse_args()

    if args.model_dir:
        model_dir = resolve_path(args.model_dir)
        model_path = resolve_path(args.model_path) if args.model_path else model_dir / "model_full.pt"
        scaler_path = resolve_path(args.scaler_path) if args.scaler_path else model_dir / "scaler.save"
    else:
        if not args.model_path or not args.scaler_path:
            raise ValueError("Provide --model-dir or both --model-path and --scaler-path.")
        model_path = resolve_path(args.model_path)
        scaler_path = resolve_path(args.scaler_path)

    require_file(model_path, "model_path")
    require_file(scaler_path, "scaler_path")

    csv_files = collect_input_csvs(args.input_csv, args.input_dir, args.input_pattern)

    if args.output_csv and len(csv_files) != 1:
        raise ValueError("--output-csv can only be used with exactly one input CSV.")

    output_dir = resolve_path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print(f"[INFO] device: {device}")
    print(f"[INFO] model: {model_path}")
    print(f"[INFO] scaler: {scaler_path}")
    print(f"[INFO] input CSV files: {len(csv_files)}")

    scaler = load_scaler(scaler_path)
    model = load_model(model_path, device)

    for csv_path in csv_files:
        if args.output_csv:
            output_path = resolve_path(args.output_csv)
        else:
            output_path = default_output_path(csv_path, args.mode_tag, output_dir)
        predict_one_csv(model, scaler, csv_path, output_path, device)


if __name__ == "__main__":
    main()
