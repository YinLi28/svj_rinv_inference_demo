# SVJ rinv Inference Workflow

This folder is the lightweight public workflow for applying the released
`rinv` regression models to user-provided Delphes ROOT files. It does not
include the full training or event-generation software.

## Contents

- `delphes_to_csv.py`: converts Delphes ROOT files to model-input CSV files.
- `predict_rinv.py`: applies a released model and scaler to CSV files.
- `plot_predictions.py`: makes quick diagnostic plots from prediction CSVs.
- `svj_rinv_inference_demo.ipynb`: notebook version of the same workflow.
- `requirements-inference.txt`: minimal Python packages for this workflow.

The released model files are stored outside this folder:

```text
../model/pt150/sig/model_full.pt
../model/pt150/sig/scaler.save
../model/pt150/sig+bg/model_full.pt
../model/pt150/sig+bg/scaler.save
../model/pt500/sig/model_full.pt
../model/pt500/sig/scaler.save
../model/pt500/sig+bg/model_full.pt
../model/pt500/sig+bg/scaler.save
```

## 1. Install Dependencies

From the repository root:

```bash
python -m pip install -r inference_workflow/requirements-inference.txt
```

Use a PyTorch installation appropriate for your CPU/GPU environment.

## 2. Convert Delphes ROOT to CSV

Put your Delphes ROOT files in a folder, for example:

```text
inference_workflow/root_files/
```

Then run:

```bash
python inference_workflow/delphes_to_csv.py \
  --input-dir inference_workflow/root_files \
  --output-dir inference_workflow/csv_files \
  --photon-pt-cut 150
```

The output CSVs contain the detector-level features expected by the model:

```text
ph_pt, ph_phi, ph_eta,
lead_jet_pt, lead_jet_eta, lead_jet_phi, lead_jet_m,
sub_jet_pt, sub_jet_eta, sub_jet_phi, sub_jet_m,
MET, met_phi
```

The script also writes optional validation columns when available:

- `rinv`: event-level truth estimate from Delphes `Particle.*` branches.
- `rinv_real`: nominal sample label parsed from the ROOT file name, for
  example `rinv0p5 -> 0.5`. This is not read from a Delphes branch and is not
  an event-by-event truth value.

These optional columns are not required for model inference.

## 3. Apply a Released Model

Example using the `pt150/sig` model:

```bash
python inference_workflow/predict_rinv.py \
  --input-dir inference_workflow/csv_files \
  --model-path model/pt150/sig/model_full.pt \
  --scaler-path model/pt150/sig/scaler.save \
  --output-dir inference_workflow/predicted_csv \
  --mode-tag pt150_sig
```

The prediction script writes one CSV per input file with a new column:

```text
rinv_pred
```

To use a different model, change `--model-path`, `--scaler-path`, and
`--mode-tag`. For example:

```bash
--model-path model/pt500/sig+bg/model_full.pt
--scaler-path model/pt500/sig+bg/scaler.save
--mode-tag pt500_sigbg
```

If this inference folder is stored outside the release repository, use absolute
paths. For example:

```bash
python /home/lyin/inference_workflow/predict_rinv.py \
  --input-dir /home/lyin/inference_workflow/csv_files \
  --model-path /home/lyin/SVJ_rinv_paper_release/model/pt500/sig/model_full.pt \
  --scaler-path /home/lyin/SVJ_rinv_paper_release/model/pt500/sig/scaler.save \
  --output-dir /home/lyin/inference_workflow/predicted_csv \
  --mode-tag pt500_sig
```

## 4. Make a Quick Plot

```bash
python inference_workflow/plot_predictions.py \
  --input-dir inference_workflow/predicted_csv \
  --output-dir inference_workflow/figures
```

This writes:

- `rinv_prediction_hist.pdf` and `rinv_prediction_hist.png`
- `rinv_truth_vs_prediction.pdf` and `rinv_truth_vs_prediction.png`, if a
  truth-like column is available.

The plotting style follows the SVJ paper-release histogram style: normalized
step histograms, white background, inward ticks on all sides, fixed `rinv`
bins, and 300 dpi export.

## Notes

- The ROOT converter assumes a Delphes tree named `Delphes`; use
  `--tree-name` if your file uses a different name.
- The default selection follows the release generation scripts:
  one photon with `pT > 150 GeV`, all jets separated from the leading photon by
  `DeltaR > 0.4`, at least two jets, subleading jet `pT > 25 GeV`,
  `|eta_j| < 4.5`, `|Delta phi_jj| > 0.8`, and `y* < 5`.
- If your Delphes files do not contain `Particle.*` branches, model prediction
  still works; only truth-validation columns are skipped.
