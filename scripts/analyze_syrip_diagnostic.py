"""Replay the four SyRIP training images and audit pose geometry without fitting."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import torch

from src.data.common import check_disk_space, checked_path, sha256
from src.data.syrip_finetuning import COCO17, DIAGNOSTIC, MANIFEST, SOURCE, load_model, original_label, predict, raw_bgr, settings
from src.data.syrip_pose_metrics import ground_truth, image_diagnostics, summarize_diagnostics
from src.data.syrip_yolo import FLIP17, PreparedDataset, clip_box, local_bytes

ASSETS = ROOT / "reports/finetuning_plan/syrip_diagnostic_assets"
RUN = ROOT / "runs/finetuning/syrip-diagnostic"
SAMPLES = {"101", "121", "279", "330"}
JOINTS = (
    "Nez", "Œil gauche", "Œil droit", "Oreille gauche", "Oreille droite",
    "Épaule gauche", "Épaule droite", "Coude gauche", "Coude droit", "Poignet gauche", "Poignet droit",
    "Hanche gauche", "Hanche droite", "Genou gauche", "Genou droit", "Cheville gauche", "Cheville droite",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def trace_predictor():
    from ultralytics.models.yolo.pose.predict import PosePredictor

    class StockTracePredictor(PosePredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            decoded, (_, logits) = preds
            head = self.model.model.model[-1]
            kpts = logits.reshape(1, 17, 3, -1)
            xy = (2 * kpts[:, :, :2] + (head.anchors[None, None] - 0.5)) * head.strides
            conf = kpts[:, :, 2:3].sigmoid()
            actual = decoded[:, 5:].reshape_as(kpts)
            self.head_xy_error = float((xy - actual[:, :, :2]).abs().max())
            self.head_score_error = float((conf - actual[:, :, 2:3]).abs().max())
            self.head_candidates = decoded[0, 4:].T.cpu().numpy().copy()
            return super().postprocess(preds, img, orig_imgs, **kwargs)

        def construct_result(self, pred, img, orig_img, img_path):
            self.canvas = pred.cpu().numpy().copy()
            self.input_rgb = img[0].cpu().clone()
            return super().construct_result(pred, img, orig_img, img_path)

    return StockTracePredictor


def source_record(row, cache):
    name = row["annotation_file"]
    require(name == "annotations/person_keypoints_train_infant.json", "Unexpected annotation source")
    if name not in cache:
        path = checked_path(SOURCE, name)
        require(sha256(path) == row["annotation_sha256"], "COCO source SHA changed")
        cache[name] = json.loads(local_bytes(path))
    source = cache[name]
    require(tuple(source["categories"][0]["keypoints"]) == COCO17, "COCO category order changed")
    candidates = [item for item in source["annotations"] if item["id"] == int(float(row["annotation_id"]))]
    require(len(candidates) == 1, "Source annotation ID must be unique")
    annotation = candidates[0]
    reference = next(item for item in source["images"] if item["id"] == annotation["image_id"])
    require(Path(row["image"]).name == reference["file_name"], "Different image in COCO reference")
    return annotation, reference, source["categories"][0]["skeleton"]


def display_series(ax, points, mask, box, skeleton, color, marker, number):
    for a, b in skeleton:
        a, b = a - 1, b - 1
        if mask[a] and mask[b]:
            ax.plot(points[[a, b], 0], points[[a, b], 1], color=color, alpha=0.9, linewidth=1.1, zorder=2)
    ax.scatter(points[mask, 0], points[mask, 1], s=25, marker=marker, color=color,
               edgecolors="#17242b" if marker == "o" else None, linewidths=0.55, zorder=4, clip_on=False)
    if number:
        for index in np.flatnonzero(mask):
            ax.annotate(str(index + 1), points[index, :2], (4, -5), textcoords="offset points",
                        fontsize=7, color="#ffffff", weight="bold", zorder=5,
                        bbox=dict(facecolor="#17242b", edgecolor="none", alpha=0.76, pad=0.9))
    x, y, w, h = box
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.1,
                           linestyle="--" if marker == "x" else "-", zorder=3))


def render(output, image, sample, truth, projected, gt_box, pred_box, skeleton, rows, threshold, score):
    height, width = image.shape[:2]
    mask = truth[:, 2] > 0
    gt_color, model_color = "#52eddf", "#ffae61"
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for mode, title in (("ground_truth", "Annotations source"), ("prediction", "Prédiction du diagnostic"),
                        ("overlay", "Annotations et prédiction")):
        fig = plt.figure(figsize=(7.7, 6.3), layout="constrained")
        layout = fig.add_gridspec(2, 1, height_ratios=(1, 0.09))
        ax, legend = fig.add_subplot(layout[0]), fig.add_subplot(layout[1])
        ax.imshow(rgb, interpolation="antialiased", extent=(-0.5, width - 0.5, height - 0.5, -0.5))
        handles = []
        if mode in {"ground_truth", "overlay"}:
            display_series(ax, truth, mask, gt_box, skeleton, gt_color, "o", number=True)
            handles.append(Line2D([], [], color=gt_color, marker="o", label=f"GT · {mask.sum()} points annotés"))
        if mode in {"prediction", "overlay"}:
            shown = np.ones(len(projected), dtype=bool) if mode == "prediction" else mask
            display_series(ax, projected, shown, pred_box, skeleton, model_color, "x", number=mode == "prediction")
            handles.append(Line2D([], [], color=model_color, marker="x", linestyle="--",
                                  label=f"Modèle · confiance boîte {score:.3f}"))
        if mode == "overlay":
            for item in rows:
                if item["visibility"] == 0:
                    continue
                j = item["coco_index"]
                color = "#97f387" if item["pck"] else "#ff6068"
                ax.plot([truth[j, 0], projected[j, 0]], [truth[j, 1], projected[j, 1]],
                        color=color, linewidth=1.45, zorder=3)
            handles.extend((Line2D([], [], color="#97f387", label="Au seuil PCK"),
                            Line2D([], [], color="#ff6068", label="Au-delà du seuil")))
        ax.set(xlim=(-0.5, width + 0.5), ylim=(height + 0.5, -0.5))
        ax.axis("off")
        ax.set_title(f"SyRIP train {sample} · {title}", loc="left", weight="bold")
        legend.axis("off")
        legend.legend(handles=handles, loc="center", ncol=2, frameon=False, fontsize=8)
        fig.savefig(output / f"{sample}_{mode}.png", dpi=155)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.3, 6.5), layout="constrained")
    y = np.arange(17)
    distances = [item["error_px"] or 0 for item in rows]
    colors = ["#208772" if item["pck"] else "#c44752" for item in rows]
    ax.barh(y, distances, color=colors, height=0.64)
    ax.axvline(threshold, color="#27354a", linestyle="--", linewidth=1.2,
               label=f"Seuil PCK {threshold:.2f} px")
    for index, item in enumerate(rows):
        value = "GT absent" if item["visibility"] == 0 else f'{item["error_px"]:.1f}'
        ax.annotate(value, (distances[index], index), (4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set(yticks=y, yticklabels=[f"{i+1:02d}  {name}" for i, name in enumerate(JOINTS)],
           xlabel="Distance GT → prédiction (pixels source)", xlim=(0, max(max(distances), threshold) * 1.23),
           title=f"SyRIP train {sample} · erreurs par articulation")
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=True, framealpha=1)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    fig.savefig(output / f"{sample}_errors.png", dpi=155)
    plt.close(fig)


def compare(row, prepared, stock, corrected, cfg, trace_cls, source_cache, output):
    annotation, reference, skeleton = source_record(row, source_cache)
    image = raw_bgr(row)
    height, width = image.shape[:2]
    require((height, width) == (reference["height"], reference["width"]), "COCO dimensions changed")
    box, truth = ground_truth(row)
    source = np.asarray(annotation["keypoints"], dtype=float).reshape(17, 3)
    mask = source[:, 2] > 0
    label = original_label(row)
    derived_box = clip_box(annotation["bbox"], width, height)
    sizes = np.asarray([width, height])
    require(np.array_equal(source[:, 2], truth[:, 2]), "COCO visibility changed")
    source_delta = float(np.abs(source[mask, :2] - truth[mask, :2]).max())
    require(source_delta < 1e-6, "COCO points changed by export")
    box_xyxy = [box[0], box[1], box[0] + box[2], box[1] + box[3]]
    np.testing.assert_allclose(box_xyxy, derived_box, rtol=0, atol=1e-6)
    np.testing.assert_allclose(label[5:].reshape(17, 3)[mask, :2], source[mask, :2] / sizes, rtol=0, atol=1e-10)
    require(np.array_equal(prepared["supervision_mask"].numpy()[0], mask), "Training supervision mask changed")
    require(np.array_equal(prepared["visible_mask"].numpy()[0], source[:, 2] == 2), "Training visibility mask changed")
    require(np.array_equal(prepared["keypoints"].numpy()[0, ~mask, :2], np.zeros((sum(~mask), 2))),
            "Unannotated points should retain zero xy under the mask")
    affine = prepared["affine"].numpy()
    gain, padding = float(affine[0, 0]), affine[:2, 2]
    size = cfg["image_size"]
    restored = (prepared["keypoints"].numpy()[0, mask, :2].astype(float) * size - padding) / gain
    roundtrip = float(np.abs(restored - source[mask, :2]).max())
    require(roundtrip < 0.001, "Training letterbox changed source keypoints")
    canvas_truth_box = prepared["boxes"].numpy()[0].astype(float) * size
    restored_box = (canvas_truth_box - np.r_[padding, 0., 0.]) / gain
    restored_box[:2] -= restored_box[2:] / 2
    np.testing.assert_allclose(restored_box, box, rtol=0, atol=0.001)

    ev = cfg["evaluation"]
    legacy = stock.predict(image, predictor=trace_cls, imgsz=size, rect=False, device="cpu", half=False,
                           augment=False, conf=ev["candidate_confidence"], iou=ev["nms_iou"],
                           max_det=ev["max_det"], verbose=False, save=False, save_txt=False)[0]
    trace = stock.predictor
    require(torch.equal(trace.input_rgb, prepared["image"]), "Model RGB tensor differs from the training reader")
    require(trace.head_xy_error < 1e-5 and trace.head_score_error < 1e-6, "Pose head decode differs")
    for det in trace.canvas:
        equals = (trace.head_candidates[:, 0] == det[4]) & np.all(trace.head_candidates[:, 1:] == det[6:], axis=1)
        require(equals.any(), "NMS changed candidate keypoints or score")
    fixed, new_detections = predict(corrected, image, cfg)
    raw_points = trace.canvas[:, 6:].reshape(-1, 17, 3).astype(float)
    raw_xy = (raw_points[..., :2] - padding) / gain
    expected = np.clip(raw_xy, 0, sizes)
    old_points = legacy.keypoints.data.cpu().numpy()
    new_points = fixed.keypoints.data.cpu().numpy()
    np.testing.assert_allclose(new_points[..., :2], expected, rtol=0, atol=0.001)
    np.testing.assert_allclose(new_points[..., 2], raw_points[..., 2], rtol=0, atol=1e-6)
    expected_boxes = np.clip((trace.canvas[:, :4] - np.tile(padding, 2)) / gain, 0, np.tile(sizes, 2))
    np.testing.assert_allclose(fixed.boxes.xyxy.cpu().numpy(), expected_boxes, rtol=0, atol=0.001)
    np.testing.assert_allclose(fixed.boxes.conf.cpu().numpy(), trace.canvas[:, 4], rtol=0, atol=1e-6)
    old_detections = [{"xyxy": b.tolist(), "score": float(s), "points": p.tolist()}
                      for b, s, p in zip(legacy.boxes.xyxy, legacy.boxes.conf, old_points, strict=True)]
    old_metrics = image_diagnostics(box, truth, old_detections, width, height, ev)
    new_metrics = image_diagnostics(box, truth, new_detections, width, height, ev)
    require(new_metrics["matched"] and new_metrics["candidates"] == 1, "Expected one matched candidate above threshold")

    best = int(np.argmax(trace.canvas[:, 4]))
    projected, score, raw_px = new_points[best], float(trace.canvas[best, 4]), raw_xy[best]
    a, b, c, d = new_detections[best]["xyxy"]
    pred_box = [a, b, c - a, d - b]
    x, y, w, h = box
    inter = max(0, min(c, x + w) - max(a, x)) * max(0, min(d, y + h) - max(b, y))
    iou = inter / (w * h + (c - a) * (d - b) - inter)
    require(iou >= ev["match_iou"], "Highest-confidence detection is not the matched box")
    threshold = ev["pck_threshold"] * math.sqrt(w * h)
    delta = projected[:, :2] - truth[:, :2]
    distance = np.linalg.norm(delta, axis=1)
    pairs = mask & mask[FLIP17]
    swapped = np.linalg.norm(projected[FLIP17, :2] - truth[:, :2], axis=1)
    rmse = lambda values: float(np.sqrt(np.mean(np.square(values))))
    centered_gt = truth[mask, :2] - truth[mask, :2].mean(axis=0)
    centered_pred = raw_px[mask] - raw_px[mask].mean(axis=0)
    scale = float(np.sum(centered_gt * centered_pred) / np.sum(centered_gt**2))
    shape_residual = np.linalg.norm(centered_pred - scale * centered_gt, axis=1)
    clipped = np.max(np.abs(raw_px - projected[:, :2]), axis=1) > 0.001
    sample = row["sample_id"].rsplit(":", 1)[1]
    points = []
    for index, name in enumerate(COCO17):
        points.append({
            "sample": sample, "coco_index": index, "coco_name": name, "joint": JOINTS[index],
            "visibility": int(source[index, 2]),
            "gt_x": float(source[index, 0]) if mask[index] else None,
            "gt_y": float(source[index, 1]) if mask[index] else None,
            "pred_x": float(projected[index, 0]), "pred_y": float(projected[index, 1]),
            "raw_x": float(raw_px[index, 0]), "raw_y": float(raw_px[index, 1]), "clipped": bool(clipped[index]),
            "confidence": float(projected[index, 2]),
            "dx": float(delta[index, 0]) if mask[index] else None, "dy": float(delta[index, 1]) if mask[index] else None,
            "error_px": float(distance[index]) if mask[index] else None, "pck_threshold_px": threshold,
            "pck": bool(distance[index] <= threshold) if mask[index] else None,
        })
    render(output, image, sample, truth, projected, box, pred_box, skeleton, points, threshold, score)
    return points, {
        "sample": sample, "width": width, "height": height, "affine": affine.tolist(),
        "gt_box_source_xywh": annotation["bbox"], "gt_box_clipped_xywh": box, "pred_box_xywh": pred_box,
        "iou": iou, "box_score": score, "candidates_after_nms": len(raw_points),
        "visibility": dict(Counter(str(int(v)) for v in source[:, 2])),
        "source_num_keypoints": annotation.get("num_keypoints"),
        "source_max_delta_px": source_delta, "gt_inverse_max_delta_px": roundtrip,
        "input_equals_training_tensor": True, "head_xy_error_canvas_px": trace.head_xy_error,
        "head_score_error": trace.head_score_error,
        "legacy_vs_fixed_max_px": float(np.abs(old_points[..., :2] - new_points[..., :2]).max()),
        "legacy_vs_fixed_boxes_max_px": float(np.abs(legacy.boxes.xyxy.cpu().numpy() - fixed.boxes.xyxy.cpu().numpy()).max()),
        "fixed_inverse_max_delta_px": float(np.abs(new_points[..., :2] - expected).max()),
        "pck_threshold_px": threshold, "counterfactual_lr_rmse_px": rmse(swapped[pairs]),
        "same_points_rmse_px": rmse(distance[pairs]), "mean_dx_dy_px": delta[mask].mean(axis=0).tolist(),
        "pre_clip_rmse_px": rmse(np.linalg.norm(raw_px[mask] - truth[mask, :2], axis=1)),
        "fit_gt_to_unclipped_prediction_scale": scale,
        "residual_after_translation_and_scale_px": rmse(shape_residual),
        "clipped_joints": [COCO17[j] for j in np.flatnonzero(clipped)],
        "legacy": old_metrics, "corrected": new_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ASSETS, help="New folder under reports/finetuning_plan")
    output = parser.parse_args().output.resolve()
    require(output != ASSETS.parent and output.is_relative_to(ASSETS.parent), "Output must stay in finetuning_plan")
    cfg = settings()
    check_disk_space(ROOT, 3 * 1024**3)
    require(sha256(MANIFEST) == cfg["view_manifest_sha256"] and
            sha256(DIAGNOSTIC) == cfg["diagnostic_manifest_sha256"], "SyRIP manifests changed")
    dataset = PreparedDataset(role="train", size=cfg["image_size"], cohort="real", manifest_path=DIAGNOSTIC,
                              source_root=SOURCE)
    require(len(dataset) == 4 and {row["sample_id"].rsplit(":", 1)[1] for row in dataset.rows} == SAMPLES,
            "Expected the four authorized diagnostic training images")
    require(all(tuple(COCO17[j].split("_")[1:]) == tuple(COCO17[i].split("_")[1:])
                and (i == j or COCO17[i].split("_")[0] != COCO17[j].split("_")[0])
                and FLIP17[j] == i for i, j in enumerate(FLIP17)), "COCO left/right permutation changed")
    output.mkdir(exist_ok=False)
    stock, digest = load_model(RUN / "last.pt", cfg)
    corrected, _ = load_model(RUN / "last.pt", cfg)
    trace_cls = trace_predictor()
    points, evidence, cache = [], [], {}
    with torch.inference_mode():
        for index, row in enumerate(dataset.rows):
            details, audit = compare(row, dataset[index], stock, corrected, cfg, trace_cls, cache, output)
            points.extend(details)
            evidence.append(audit)
    historical = json.loads(local_bytes(RUN / "epoch_100_metrics.json"))
    legacy = summarize_diagnostics([row["legacy"] for row in evidence])
    np.testing.assert_allclose(legacy["labeled"]["rmse_letterbox_normalized_matched"],
                               historical["diagnostics"]["labeled"]["rmse_letterbox_normalized_matched"], atol=1e-9)
    require(legacy["labeled"]["pck_end_to_end"] == historical["diagnostics"]["labeled"]["pck_end_to_end"],
            "Historical PCK did not reproduce")
    with (output / "joint_errors.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    result = {"checkpoint_sha256": digest, "images": evidence, "legacy": legacy,
              "corrected": summarize_diagnostics([row["corrected"] for row in evidence])}
    (output / "checks.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Audit reproductible enregistré dans {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
