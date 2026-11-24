# NANNYCARE

NANNYCARE is a research project for webcam-based infant sleep monitoring. It explores how computer vision can extract body pose and movement observations from RGB video. A conventional camera provides footage for manual review. NANNYCARE investigates whether time-stamped observations could help users review long recordings and identify periods that merit attention.

## Project status

| Status | Capability |
| --- | --- |
| Implemented | Local YOLO11n-Pose inference on an image or a bounded macOS webcam stream, with COCO17 results in image coordinates. Dataset readers, validated data transforms, prepared input contracts and a local evaluation CLI. |
| Experimental | SyRIP pose fine-tuning, synthetic annotation and scene-leakage audits, a video respiration baseline on AIR-400 and a separate Robin PSG signal pipeline. MINI-RGBD and InfAnFace provide research inputs for body and facial landmarks. |
| Planned | Continuous overnight capture, tracking and movement analysis, facial visibility assessment, unusual-event detection, alerts and nightly reports. |

This project has no clinical validation. Its outputs cannot diagnose disease, reliably detect apnea or prevent sudden infant death syndrome. Pose estimates can miss infants and joints, especially under occlusion or poor lighting. The image benchmarks do not measure overnight webcam performance.

## Architecture

`src/data/` contains dataset readers, provenance and geometry checks, tensor adapters and the SyRIP pose predictor and metrics. `src/experiments/air400_phase2b/` contains the AIR-400 baseline and protocol. `scripts/` exposes preparation, notebook, inference, evaluation and training commands. `configs/` holds versioned dataset and model contracts. `tests/` contains automated checks and `notebooks/` contains source notebooks.

The Python 3.12 stack uses NumPy, pandas, OpenCV, PyTorch and Pillow for image and tensor processing, HDF5 and MNE for signal data, Ultralytics and pycocotools for SyRIP pose and evaluation, and Matplotlib, Jupyter and pytest for research and verification. Data, prepared manifests, checkpoints, execution logs and notebook outputs live locally outside the publication scope.

## Installation

Run commands from the project root. The two installation profiles below were verified in fresh Python 3.12.13 environments on Apple silicon macOS using the official PyPI index. The saved SyRIP pilot uses CPU FP32. PyTorch included MPS support, but MPS was unavailable in the validation session. Keep one OpenCV distribution per environment.

**Data readers, notebooks and tests** on a fresh checkout with no existing `.venv`

```sh
uv venv --python 3.12 .venv
uv --no-config pip install --default-index https://pypi.org/simple --only-binary :all: \
  --python .venv/bin/python -r requirements.txt
uv pip check --python .venv/bin/python
```

**SyRIP pose and webcam** on a separate fresh checkout with no existing `.venv`. This profile uses the pilot pins and GUI-capable OpenCV. The pose launcher expects the checkout's own `.venv/bin/python`.

```sh
uv venv --python 3.12 .venv
sed '/^opencv-python-headless/d' requirements.txt |
  uv --no-config pip install --default-index https://pypi.org/simple --only-binary :all: \
    --python .venv/bin/python -r - -r configs/yolo_syrip/requirements.finetuning.txt
uv pip check --python .venv/bin/python
```

The historical locks cover different experiments. The proposed hash-pinned YOLO environment in `configs/yolo_syrip/requirements.proposed.txt` was never used for the measured pilot. The local working YOLO environment already contains the approved pose stack. Use that environment as-is if reproducing the local run.

## Datasets and prepared views

Obtain each dataset separately from the rights holder or the authorized institutional distribution. Place the extracted directories under `Data/`. General readers also accept `NANNYCARE_DATA_ROOT` or the `data_root` key in an ignored `config.local.json`. The SyRIP pilot and some historical validators expect the exact project-local directory layout and pinned train/validation manifests.

| Dataset directory | Research use and access |
| --- | --- |
| `Data/syrip` | COCO17 body pose in real and synthetic images. Use the authors' access instructions and verify rights for the individual source collections. The historical real pilot has 143 train and 42 validation images. The geometry and scene audit admits 139 train and 40 validation real images in a separate derived view. [FiDIP and SyRIP](https://github.com/ostadabbas/Infant-Pose-Estimation) |
| `Data/MINI-RGBD_web` | RGB, depth and indexed body joints. The strict view contains 7,507 frames. Fraunhofer specifies CC BY-NC-SA 4.0 terms. [Dataset terms](https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/mini-rgbd-license.txt) |
| `Data/infanface-public` | Facial landmarks in a 409-image strict view. The authors specify non-commercial research use and restrict product incorporation. [InfAnFace terms and access](https://github.com/ostadabbas/Infant-Facial-Landmark-Detection-and-Tracking/blob/master/readme.md#licence) |
| `Data/AIR_400` | Video and HDF5 respiration targets. The 271-clip experimental view uses the authors' endpoint interpolation convention. The physiological clock is unverified. Confirm video rights separately from the code licence. [AIR-400](https://github.com/michaelwwan/air-400) |
| `Data/neonatal_robin_polysomnography` | Nineteen EDF/TXT recordings and experimental supervision on the authors' grid. Confirm data-use rights and handle recordings as sensitive. [Robin PSG record](https://zenodo.org/records/7711137) |

The pinned local manifests in `reports/phase2d/v3/`, `reports/phase4/syrip/v1/` and `reports/preprocessing_final/` record group membership, original hashes, exclusion reasons and clock conventions. Obtain them through the same authorized local access as the data when reproducing existing results. The development checkout keeps current training runs, the official checkpoint and reproducibility evidence locally. Restoration records for older sessions and executed notebooks are stored with the private archive. A data-free checkout can run the synthetic-fixture tests and image inference with the authorized reference checkpoint. [Dataset sources and research notes](docs/dataset_sources.md) · [Input contracts](configs/model_input_contracts.json)

### Preparation and notebooks

From a checkout with the prepared views and local data, these commands check the real SyRIP pilot and the pinned Robin manifest:

```sh
.venv/bin/python -B scripts/syrip_train.py check
.venv/bin/python -B scripts/finalize_robin_manifest.py
```

For a targeted annotation analysis, `scripts/analyze_datasets.py` accepts `--data-root`, `--reports` and `--dataset`. It needs the existing `file_inventory.csv` in the selected reports folder and writes outputs there. Use a project-local working copy of the authorized inventory for a new analysis. Historical full inventory and preparation commands can include reserved assets. Keep them out of a train/validation-only reproduction.

The notebook runner uses the local Jupyter stack and writes executed copies privately. The AIR-400 result notebook reads the saved baseline outputs. Rerunning it does not train a model.

```sh
.venv/bin/python -B scripts/run_air400_baseline_notebook.py
```

## Local pose inference

Keep the official `weights/yolo11n-pose.pt` with the SHA-256 pinned in the pilot configuration. If it is absent and you have confirmed the applicable terms, download that checkpoint from Ultralytics and verify it before use. [Pinned reference](configs/yolo_syrip/finetuning.json) · [Ultralytics licensing](https://www.ultralytics.com/license)

```sh
mkdir -p weights
if [ ! -e weights/yolo11n-pose.pt ]; then
  curl --fail --location --output weights/yolo11n-pose.pt.part \
    https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11n-pose.pt &&
  printf '%s  %s\n' \
    '869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0' \
    weights/yolo11n-pose.pt.part | shasum -a 256 -c &&
  mv -n weights/yolo11n-pose.pt.part weights/yolo11n-pose.pt
fi
```

Use an existing image you are authorized to process. Run the short webcam check only with permission to activate the Mac camera. It displays a local preview without saving or transmitting video. The installed OpenCV build must support its GUI. Press Q or Escape to close the preview.

```sh
.venv/bin/python -B scripts/syrip_infer.py --baseline weights/yolo11n-pose.pt \
  --image /path/to/authorized-image.jpg
.venv/bin/python -B scripts/syrip_infer.py --baseline weights/yolo11n-pose.pt \
  --webcam 0 --frames 30 --show > /dev/null
```

## Evaluation and training reproduction

With the pinned pilot views installed, evaluate the reference on the 42 real validation images. Add `--finetuned runs/finetuning/syrip-pilot/best.pt` to compare a retained checkpoint against it. Use a new run name each time.

```sh
.venv/bin/python -B scripts/syrip_evaluate.py --baseline weights/yolo11n-pose.pt \
  --run coco-pilot-validation
```

The historical pilot used 320-pixel inputs, CPU FP32, a batch of two, up to five epochs and 360 optimizer updates. The training CLI requires explicit authorization. The preflight computes one batch loss without optimizer updates.

```sh
.venv/bin/python -B scripts/syrip_train.py preflight --weights weights/yolo11n-pose.pt

# Run only when explicitly authorized for the pinned historical protocol.
.venv/bin/python -B scripts/syrip_train.py train --stage fit --authorize-training \
  --weights weights/yolo11n-pose.pt --run reproduce-pilot
```

`scripts/syrip_professional.py` implements the controlled optimizer experiment A and requires the local protocol and a passing pytest XML report. The AIR-400 protocol and baseline entry points are `python -m src.experiments.air400_phase2b.protocol verify` and `python -m src.experiments.air400_phase2b.train --stage run --run-dir PATH_TO_PREPARED_NEW_RUN`. Use the baseline reproduction preparation script and a fresh run path before any authorized AIR training.

**Full SyRIP fine-tuning remains blocked.** The synthetic cohort has unresolved alignment and shared scenes across partitions. The full-run proposal stays versioned for future research. The 199 reserved SyRIP test references are outside the pilot and evaluation workflows.

## Measured results

| Model on the same 42 historical validation images | Box AP 50–95 | Pose AP OKS 50–95 |
| --- | ---: | ---: |
| Official YOLO11n-Pose COCO reference | 77.91% | 45.95% |
| Best checkpoint from the first fine-tune | 62.12% | 13.81% |
| Best end-of-epoch checkpoint from experiment A | 79.19% | 31.61% |

The initial model remains the reference for pose. The 40-image derived view is a separate benchmark. In the SyRIP annotation audit, 694 comparisons matched MINI-RGBD source coordinates before rendering. Scene overlap and missing render geometry kept the full synthetic cohort outside the release. The derived cohort uses 139 training and 40 validation images, all real.

The AIR-400 temporal CNN's held-out group RMSE was 0.064018, above the training-mean baseline of 0.063378 in uncalibrated HDF5 units. Robin PSG remains a separate signal experiment on the authors' time grid. [Methods, limitations and retained evidence](docs/dataset_sources.md#synthèse-scientifique)

## Tests and publication scope

The following tests use synthetic fixtures and work without private data, reports or weights:

```sh
.venv/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/test_syrip_yolo.py::test_geometry_inverse_and_padding \
  tests/test_model_input_contracts.py::test_pose_input_fixed_stats_preserves_geometry_and_missing \
  tests/test_model_input_contracts.py::test_moment_resampling_padding_and_channels
```

Additional suites require prepared manifests or the five authorized datasets. A legacy SyRIP 2C loader with no explicit role can eagerly open a reserved annotation file. Keep the four documented deselections and a reserved-path guard when running the local train/validation-only suite. The local Git scanner verifies ignored and candidate paths. [SyRIP loader follow-up](docs/dataset_sources.md#chargeur-syrip-2c)

```sh
.venv/bin/python -B scripts/check_git_safety.py
```

Keep infant media, medical signals, detailed annotations, partitions, executed notebooks, checkpoints and credentials outside GitHub. NANNYCARE's own distribution licence is pending the owner's choice. Ultralytics separately publishes AGPL-3.0 and Enterprise terms for its software and models. Dataset permissions remain governed by their sources. [Ultralytics licensing](https://www.ultralytics.com/license)
