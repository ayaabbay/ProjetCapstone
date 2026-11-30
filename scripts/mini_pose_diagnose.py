"""Read-only MINI-RGBD pose diagnostics and inference-only decoder comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from scripts.mini_pose_evaluate import normalized_errors, scores
from scripts.mini_pose_train import guard, load_checkpoint, load_config, loader, model_from, run_path, signature
from src.data.common import sha256, write_json
from src.data.mini_pose import MiniPoseDataset, partition, read_frame, source_path
from src.data.mini_rgbd_loader import JOINT_NAMES
from src.data.phase2d_v3_recovery import read_joints_bytes
from src.models.mini_pose_decoders import METHODS, decode_method

REFERENCE = ROOT / "runs/finetuning/mini-fit-v1"
ESSENTIAL = (7, 8, 10, 11, 20, 21, 22, 23)
SHOW = (20, 21, 22, 23, 7, 8, 10, 11)
BLOCKS = (25, 50, 100)
SHOW_FRAMES = (0, 250, 521, 786, 999)


def foreground(row):
    rel = row["fg_mask"]
    if rel != f"{row['sequence']}/fg_mask/mask_{row['frame_id']}.png":
        raise ValueError(f"Unexpected MINI-RGBD mask path: {row['sample_id']}")
    mask = cv2.imread(str(source_path(rel)), cv2.IMREAD_UNCHANGED)
    if (mask is None or mask.shape != (480, 640) or mask.dtype != np.uint8
            or np.any((mask != 0) & (mask != 255) & (mask != 1))):
        raise ValueError(f"Expected a binary foreground mask: {row['sample_id']}")
    return mask != 0


def paint_point(im, xy, color, letter):
    x, y = np.rint(xy).astype(int)
    cv2.circle(im, (x, y), 6, (10, 10, 10), 4, cv2.LINE_AA)
    cv2.circle(im, (x, y), 6, color, 2, cv2.LINE_AA)
    cv2.putText(im, letter, (x + 7, y - 6), cv2.FONT_HERSHEY_SIMPLEX, .45, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(im, letter, (x + 7, y - 6), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)


def plot_heatmaps(path, row, heatmaps, truth, decoded, inverse, size):
    rgb, _ = read_frame(row)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = heatmaps.shape[-2:]
    tiles = []
    for joint in SHOW:
        logits = heatmaps[joint]
        peak = np.exp(logits - logits.max())
        canvas = cv2.resize(peak, (size[1], size[0]))
        xy_heat = cv2.warpAffine(canvas, inverse[:2], (640, 480))
        palette = cv2.applyColorMap(np.uint8(xy_heat * 255), cv2.COLORMAP_INFERNO)
        alpha = .8 * xy_heat[..., None]
        view = np.uint8(bgr * (1 - alpha) + palette * alpha)
        paint_point(view, truth[joint], (80, 255, 100), "GT")
        paint_point(view, decoded[joint], (35, 100, 255), "P")
        view = cv2.resize(view, (384, 288), interpolation=cv2.INTER_AREA)
        text = f"{joint} {JOINT_NAMES[joint]} | {np.linalg.norm(decoded[joint] - truth[joint]):.1f} px"
        cv2.rectangle(view, (0, 0), (384, 24), (23, 23, 23), -1)
        cv2.putText(view, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .49, (248, 248, 248), 1, cv2.LINE_AA)
        tiles.append(view)
    board = cv2.vconcat([cv2.hconcat(tiles[start:start + 4]) for start in (0, 4)])
    if not cv2.imwrite(str(path), board):
        raise OSError("Could not write heatmap overlay")


def grouped_ci(delta, width, seed=2026):
    blocks = [delta[i:i + width] for i in range(0, len(delta), width)]
    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, len(blocks), size=(3000, len(blocks)))
    sums = np.array([x.sum() for x in blocks])
    counts = np.array([len(x) for x in blocks])
    values = sums[chosen].sum(1) / counts[chosen].sum(1)
    return np.quantile(values, (.025, .975)).tolist()


def temporal_order(rows):
    """Partition manifests can contain recovered frames appended at the end."""
    if len({r["sequence"] for r in rows}) != 1:
        raise ValueError("Temporal blocks require one validation sequence")
    frames = [int(r["frame_id"]) for r in rows]
    if len(set(frames)) != len(frames):
        raise ValueError("Duplicate temporal frame in validation")
    return np.argsort(frames)


def confidence_stats(score, correct):
    p, y = score.ravel(), correct.ravel()
    n = int(y.sum())
    ranks = rankdata(p)
    auc = float((sum(ranks[y]) - n * (n + 1) / 2) / (n * (len(y) - n))) if 0 < n < len(y) else None
    high = np.argsort(-p, kind="stable")[:len(y) // 2]
    return {"definition": "peak spatial softmax mass at T=1; uncalibrated",
            "auroc_pck10": auc, "pck10_top_half_by_confidence": float(y[high].mean()),
            "pck10_all": float(y.mean()), "median_raw_score": float(np.median(p))}


@torch.inference_mode()
def decoder_comparison(model, data, cfg, output, check):
    predicted = {method: [] for method in METHODS}
    ref, valid, shapes, masses, fixtures = [], [], [], [], []
    offset = 0
    for batch in loader(data, cfg["batch_size"]):
        check()
        logits = model(batch["image"])
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite network heatmaps")
        inv = batch["inverse"]
        for policy in METHODS:
            points = decode_method(logits, cfg["size_hw"], inv, policy)
            if not torch.isfinite(points).all():
                raise ValueError(f"Non-finite decoder coordinates: {policy}")
            predicted[policy].append(points.numpy())
        ref.append(batch["source_xy"].numpy())
        valid.append(batch["source_mask"].numpy())
        shapes.append(batch["size_wh"].numpy())
        flat = logits.flatten(-2)
        masses.append((flat.amax(-1) - flat.logsumexp(-1)).exp().numpy())
        for i in range(len(logits)):
            row = data.rows[offset + i]
            if int(row["frame_id"]) in SHOW_FRAMES:
                fixtures.append((logits[i:i + 1].clone(), inv[i:i + 1].clone()))
                plot_heatmaps(output / f"heatmaps-{row['frame_id']}.png", row, logits[i].numpy(),
                              ref[-1][i], predicted["historical_local3"][-1][i], inv[i].numpy(), cfg["size_hw"])
        offset += len(logits)
    truth, visible, wh = [np.concatenate(item, axis=0) for item in (ref, valid, shapes)]
    predicted = {m: np.concatenate(v) for m, v in predicted.items()}
    original_eval = np.load(REFERENCE / "evaluation/predictions.npz")
    with original_eval as recorded:
        np.testing.assert_array_equal(recorded["ids"], [row["sample_id"] for row in data.rows])
        np.testing.assert_array_equal(predicted["historical_local3"], recorded["after"])
    inputs = {m: normalized_errors({"xy": pred, "truth": truth, "eligible": visible, "wh": wh})
              for m, pred in predicted.items()}
    before = inputs["historical_local3"]
    base_hits = before[1] & (before[2] <= 10)
    entries = {}
    homologues = [entry["mini"] for entry in json.loads((ROOT / "configs/mini_rgbd/anatomy.json").read_text())["matches"]
                  if entry["status"] == "homologous"]
    base_joints = [scores(before, [j]) for j in range(25)]
    order = temporal_order(data.rows)
    for m, metrics in inputs.items():
        measures = []
        for i in range(35):
            logits, inv = fixtures[i % len(fixtures)]
            t = perf_counter()
            decode_method(logits, cfg["size_hw"], inv, m)
            if i >= 5:
                measures.append((perf_counter() - t) * 1000)
        hitting = metrics[1] & (metrics[2] <= 10)
        delta = (hitting.astype(float) - base_hits).mean(1)
        by_joint = [scores(metrics, [j]) for j in range(25)]
        regressions = [JOINT_NAMES[j] for j in ESSENTIAL if
                       by_joint[j]["pck_px"]["10"] < base_joints[j]["pck_px"]["10"] - .02
                       or by_joint[j]["mean_px"] > base_joints[j]["mean_px"] + max(2., .05 * base_joints[j]["mean_px"])]
        bounds = {str(block): grouped_ci(delta[order], block) for block in BLOCKS}
        entry = {"all_25": scores(metrics, list(range(25))), "homologous_12": scores(metrics, homologues),
                 "joint": dict(zip(JOINT_NAMES, by_joint, strict=True)), "delta_pck10": float(delta.mean()),
                 "temporal_bootstrap_ci95": bounds, "essential_regressions": regressions,
                 "confidence": confidence_stats(np.concatenate(masses), hitting),
                 "decode_only_ms_p50_p95": np.quantile(measures, (.5, .95)).tolist()}
        entry["qualifies"] = delta.mean() >= .005 and bounds["50"][0] > 0 and not regressions
        entries[m] = entry
        print(m, "PCK@10", f"{entry['all_25']['pck_px']['10']:.2%}", "delta", f"{delta.mean():+.2%}",
              "CI 50", bounds["50"], "regressions", regressions, "ms", entry["decode_only_ms_p50_p95"], flush=True)
    return entries, predicted["historical_local3"], truth


def q(data):
    return np.quantile(data, (.05, .5, .95), axis=0).round(4).tolist()


def annotation_distribution(cfg, output, prediction, expected_truth):
    data = {role: partition(role, cfg) for role in ("train", "validation")}
    metadata = {}
    embedding_xy = {}
    background_samples = {}
    panels = []
    bounds = {"valid_projected_targets": 0, "total_targets": 0, "max_inverse_px": 0.,
              "max_oracle_dark_px": 0., "max_oracle_argmax_px": 0.}

    def labels(row):
        values = []
        for key in ("joints_2Ddep", "joints_3D"):
            expected = f"{row['sequence']}/{key}/syn_{key}_{row['frame_id']}.txt"
            if row[key] != expected:
                raise ValueError("Misaligned MINI modality path")
            record, digest = read_joints_bytes(source_path(expected))
            if digest != row[key + "_sha256"]:
                raise ValueError("Changed 2D or 3D annotation")
            values.append(record[:, :3])
        return tuple(values)

    for role, rows in data.items():
        for seq in sorted({r["sequence"] for r in rows}):
            local = [row for row in rows if row["sequence"] == seq]
            with ThreadPoolExecutor(max_workers=3) as pool:
                pair = list(pool.map(labels, local))
            xy, xyz = (np.stack(a) for a in zip(*pair, strict=True))
            if role == "validation":
                np.testing.assert_array_equal(xy[:, :, :2].astype(np.float32), expected_truth)
            if not ((xy[:, :, :2] >= 0) & (xy[:, :, :2] < [640, 480])).all():
                raise ValueError("Off-raster native target")
            if np.max(np.abs(xy[:, :, 2] - xyz[:, :, 2] * 1000)) > 1.001:
                raise ValueError("2D/3D z inconsistency")
            # Published local numeric comparison: joints projected on the registered native camera.
            projection = xyz[:, :, :2] / xyz[:, :, 2:3] * [588.678432687214, 590.2569776747162] + [322.72043077838856, 237.96786001395586]
            rmse = np.sqrt(np.mean((xy[:, :, :2] - projection) ** 2))
            if rmse > .1:
                raise ValueError(f"2D/3D native projection inconsistency in {seq}")
            frame2d = xy[:, :, :2]
            hips = (frame2d[:, 1] + frame2d[:, 2]) / 2
            shoulders = (frame2d[:, 16] + frame2d[:, 17]) / 2
            scale = np.linalg.norm(hips - shoulders, axis=-1)
            if (scale <= 0).any():
                raise ValueError("Degenerate reference torso")
            embedding_xy[seq] = (frame2d - hips[:, None]) / scale[:, None, None]
            edges = [(20, 22), (21, 23), (18, 20), (19, 21), (7, 10), (8, 11)]
            record = {"count": len(local), "role": role, "torso_px_q": q(scale), "projection_component_rmse_px": rmse,
                      "raw_3d_edge_length_q05_p50_p95": {f"{a}-{b}": q(np.linalg.norm(xyz[:, a] - xyz[:, b], axis=-1))
                                                        for a, b in edges},
                      "joints_xy_q05_p50_p95": {JOINT_NAMES[j]: q(frame2d[:, j]) for j in SHOW}}
            metadata[seq] = record
            bg = []
            seq_tiles = []
            for i in np.linspace(0, len(local) - 1, 8, dtype=int):
                row = local[i]
                im, _ = read_frame(row)
                mask = foreground(row)
                occupancy = float(mask.mean())
                if not .01 < occupancy < .70:
                    raise ValueError(f"Unexpected foreground occupancy {occupancy}")
                background = np.asarray(im, dtype=np.uint8)[~mask]
                # Coarse RGB joint histogram excludes the rendered foreground.
                bins = background // 64
                hist = np.bincount(bins[:, 0] * 16 + bins[:, 1] * 4 + bins[:, 2], minlength=64)
                bg.append(hist / hist.sum())
                if len(seq_tiles) < 4:
                    panel = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (224, 168))
                    for j in SHOW:
                        x, y = np.rint(frame2d[i, j] * [224/640, 168/480]).astype(int)
                        cv2.circle(panel, (x, y), 2, (100, 255, 130), -1)
                    cv2.putText(panel, f"{seq}/{row['frame_id']}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, .43,
                                (250, 252, 250), 1, cv2.LINE_AA)
                    seq_tiles.append(panel)
            background_samples[seq] = np.mean(bg, axis=0)
            panels.append(cv2.hconcat(seq_tiles))

    backgrounds = {seq: float(.5 * np.abs(h - background_samples["01"]).sum()) for seq, h in background_samples.items()}
    nearest = {}
    for seq, vec in embedding_xy.items():
        other = np.concatenate([data[:, SHOW] for other_seq, data in embedding_xy.items() if other_seq != seq and other_seq != "01"])
        dist, _ = cKDTree(other.reshape(len(other), -1)).query(vec[:, SHOW].reshape(len(vec), -1))
        nearest[seq] = q(dist / np.sqrt(len(SHOW)))
    if not cv2.imwrite(str(output / "sequence-contact-sheet.png"), cv2.vconcat(panels)):
        raise OSError("Could not write sequence contact sheet")
    # Presence on the rendered silhouette is not a visibility annotation.
    mask_rates = {}
    retained = temporal_order(data["validation"])[np.linspace(0, len(data["validation"]) - 1, 100, dtype=int)]
    gt_hits, det_hits = [], []
    for i in retained:
        mask = foreground(data["validation"][i])
        gt_xy = np.rint(expected_truth[i]).astype(int)
        pred_xy = np.rint(prediction[i]).astype(int)
        gt_hits.append(mask[gt_xy[:, 1], gt_xy[:, 0]])
        inside = ((pred_xy >= 0) & (pred_xy < [640, 480])).all(1)
        pred_valid = pred_xy[inside]
        seen = np.zeros(25, bool)
        seen[inside] = mask[pred_valid[:, 1], pred_valid[:, 0]]
        det_hits.append(seen)
    for index in SHOW:
        prediction_on_fg = np.mean(det_hits, axis=0)[index]
        mask_rates[JOINT_NAMES[index]] = {"reference_on_fg": float(np.mean(gt_hits, axis=0)[index]),
                                        "prediction_off_fg": float(1 - prediction_on_fg)}
    # Verify the real preprocessing affine and the analytic target/decode loop on a val batch.
    sample = next(iter(loader(MiniPoseDataset("validation", cfg), cfg["batch_size"])))
    labels2 = sample["points"]
    inverse = sample["inverse"]
    label_back = torch.cat((labels2, torch.ones_like(labels2[..., :1])), -1) @ inverse[:, :2, :].transpose(-2, -1)
    bounds["total_targets"] = sample["mask"].numel()
    bounds["valid_projected_targets"] = int(sample["mask"].sum())
    bounds["max_inverse_px"] = float((label_back - sample["source_xy"]).abs().max())
    x, y = (labels2 + .5).div(4).sub(.5).unbind(-1)
    d2 = ((torch.arange(64) - x[..., None]).square().unsqueeze(-2)
          + (torch.arange(48) - y[..., None]).square().unsqueeze(-1))
    gaussian = -d2 / (2 * cfg["gaussian_sigma_heatmap"] ** 2)
    for name in ("argmax", "dark"):
        recovered = decode_method(gaussian, cfg["size_hw"], inverse, name)
        bounds[f"max_oracle_{name}_px"] = float((recovered - sample["source_xy"]).norm(dim=-1).max())
    if bounds["max_inverse_px"] > .001 or bounds["max_oracle_argmax_px"] > 7.2 or bounds["max_oracle_dark_px"] > 1.:
        raise ValueError("Unexpected inverse or Gaussian target/decode error")
    return {"sequence": metadata, "pose_nearest_other_training_sequence_q05_p50_p95": nearest,
            "background_histogram_TV_to_validation": backgrounds, "foreground_100_frames": mask_rates,
            "geometry": bounds, "visibility": "No occlusion annotation; loss mask is finite and in raster."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--recover-diagnostic", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    if sha256(REFERENCE / "best.pt") != "441028b6adcc4080e45d12dca20de2f5d13527bc75a8726a3a2f18d63b3ac02c":
        raise ValueError("Unexpected historical checkpoint")
    ckpt = load_checkpoint(REFERENCE / "best.pt")
    if ckpt["signature"] != signature(cfg) or ckpt["epoch"] != 5:
        raise ValueError("Historical checkpoint differs from validated protocol")
    output = run_path(args.run)
    output.mkdir(exist_ok=args.recover_diagnostic)
    if (output / "diagnostics.json").exists():
        raise FileExistsError("Existing completed diagnostic")
    started = monotonic()
    check = lambda: guard(cfg, started, 0, 480)
    model = model_from(cfg).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    val = MiniPoseDataset("validation", cfg)
    entries, pred, truth = decoder_comparison(model, val, cfg, output, check)
    symptoms = annotation_distribution(cfg, output, pred, truth)
    check()
    qualified = [name for name in METHODS if entries[name]["qualifies"]]
    result = {"validation": len(val), "historical_predictions_exactly_reproduced": True,
              "optimizer_updates": 0, "decoder": entries, "data_diagnostic": symptoms,
              "temporal_order": "Sorted by numeric frame_id within sequence 01 before bootstrapping",
              "selected": max(qualified, key=lambda name: entries[name]["all_25"]["pck_px"]["10"],
                              default="historical_local3"),
              "selection_rule": "PCK10 gain ≥0.5pp; positive lower CI at block size 50; zero essential regressions",
              "seconds": monotonic() - started}
    write_json(output / "diagnostics.json", result)
    print("géométrie", symptoms["geometry"], "foreground", symptoms["foreground_100_frames"], flush=True)
    print("décodage sélectionné", result["selected"], "sortie", output / "diagnostics.json", flush=True)


if __name__ == "__main__":
    main()
