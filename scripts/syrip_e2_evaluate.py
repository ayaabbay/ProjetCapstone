"""Evaluate the fixed E2 endpoint without reading any reserved partition."""

from pathlib import Path
import argparse
import sys
from collections import defaultdict
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from scipy.stats import rankdata

from scripts.mini_pose_prepare_transfer import SYRIP_AUDIT
from scripts.mini_pose_train import guard, load_checkpoint, read_json, rss_mib, save_json
from scripts.syrip_next_train import e2_destination, sealed_inputs
from scripts.syrip_transfer import initialize_model
from src.data.common import checked_path, sha256
from src.data.mini_pose import prepare_rgb
from src.data.syrip_augmentation import photometric
from src.data.syrip_finetuning import COCO17, load_model, predict, settings
from src.data.syrip_pose_metrics import match_detections
from src.data.syrip_topdown import crop_tensor, load_syrip, pick_detection
from src.data.syrip_transfer_metrics import arrays, packet, summarize, SUBSETS
from src.models.mini_pose import decode

BASE = ROOT / "runs/finetuning"
OUT = BASE / "syrip-next-E2"
NAMES = ("A", "B", "E2_annotated", "E2_YOLO", "YOLO")


def degraded(frame, gt, scenario, index, light):
    if scenario == "mild" or scenario == "strong":
        image = photometric(frame.astype(np.float32)/255, light[scenario], np.random.default_rng(2026+index))
        return np.rint(image*255).astype(np.uint8)
    if scenario == "blur":
        return cv2.GaussianBlur(frame, (0, 0), 2)
    if scenario in ("background", "occlusion"):
        h, w = frame.shape[:2]
        x, y, r, b = np.rint(gt).astype(int)
        x, r = np.clip([x, r], 0, w)
        y, b = np.clip([y, b], 0, h)
        if scenario == "background":
            image = cv2.GaussianBlur(frame, (0, 0), 9)
            image = np.rint(image.astype(float)*.55+65).astype(np.uint8)
            image[y:b, x:r] = frame[y:b, x:r]
        else:
            image = frame.copy()
            image[y+int(.52*(b-y)):y+int(.77*(b-y)), x+int(.17*(r-x)):x+int(.83*(r-x))] = 105
        return image
    return frame


def jitter(box, index):
    a = np.asarray(box, dtype=float)
    extent = a[2:]-a[:2]
    center = (a[2:]+a[:2])/2 + extent*np.array([(-1)**index*.12, (-1)**(index//2)*.09])
    return np.r_[center-extent*.425, center+extent*.425]


def infer(model, frame, size, expansion, box):
    start = monotonic()
    if box is None:
        image, transform = prepare_rgb(frame, size)
        inverse = torch.tensor(np.linalg.inv(transform), dtype=torch.float32)
    else:
        image, inverse = crop_tensor(frame, box, size, expansion)
    prepared = monotonic()
    heatmaps = model(image[None])
    forward = monotonic()
    coords = decode(heatmaps, size, inverse[None])[0].numpy()
    flat = heatmaps[0].flatten(1)
    confidence = (flat.amax(1)-flat.logsumexp(1)).exp().numpy()
    end = monotonic()
    return coords, confidence, np.diff([start, prepared, forward, end])*1000


def ranking(rows):
    truth, scores = [], []
    for row in rows:
        if row["joint_scores"] is not None:
            for error, score, visible in zip(row["distance_px"], row["joint_scores"], row["visibility"], strict=True):
                if visible and error is not None:
                    truth.append(error <= .1*row["scale"])
                    scores.append(score)
    n, m = sum(truth), len(truth)-sum(truth)
    ranks = rankdata(scores)
    return {"auroc_on_covered": float((ranks[truth].sum()-n*(n+1)/2)/(n*m)) if n and m else None,
            "covered_ranked": len(truth)}


def report(rows, ranked_ap):
    # A single ranked candidate has meaning only in the matched localization setting.
    score = summarize(rows if ranked_ap else [{**p, "pose_score": None} for p in rows])
    score["confidence_covered"] = ranking(rows)
    swaps, candidates = 0, 0
    for row in rows:
        if row["prediction"] is None:
            continue
        for i in range(1, 17, 2):
            if not all(row["visibility"][i:i+2]):
                continue
            t, p = np.array(row["xy"][i:i+2]), np.array(row["prediction"][i:i+2])
            separation = np.linalg.norm(t[0]-t[1])
            if separation > .05*row["scale"]:
                d = np.linalg.norm(p-t, axis=1)
                s = np.linalg.norm(p-t[::-1], axis=1)
                swaps += int((s < d).all() and s.sum() < separation)
                candidates += 1
    score["swap_like_pairs"], score["eligible_side_pairs"] = swaps, candidates
    return score


def confidence_packet(ref, frame, xy, confidence, box=None):
    sample, gt, points, vis = ref
    data = packet(sample["sample_id"], sample["scene_group"], points, vis,
                  np.r_[gt[:2], gt[2:]-gt[:2]], frame.shape[1::-1], xy, confidence)
    data["crop_or_detection_xyxy"] = None if box is None else list(box)
    return data


@torch.inference_mode()
def run_condition(rows, models, detector, ycfg, cfg, expansion, scenario, light, check):
    outputs = {name: [] for name in NAMES}
    times = []
    for index, row in enumerate(rows):
        check()
        raw, gt, points, vis = load_syrip(row, SYRIP_AUDIT)
        frame = degraded(raw, gt, scenario, index, light)
        ref = row, gt, points, vis
        start = monotonic()
        detections = predict(detector, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), ycfg)[1]
        picked = pick_detection(detections, *frame.shape[1::-1], ycfg["evaluation"]["diagnostic_confidence"])
        detect_time = (monotonic()-start)*1000
        chosen = None if picked is None else picked["xyxy"]
        box = jitter(chosen,index) if scenario == "box_jitter" and chosen is not None else chosen
        annotations = np.r_[gt[:2], gt[2:]-gt[:2]]
        yolo_match = picked is not None and match_detections(annotations, [picked], ycfg["evaluation"])[1] is not None
        ypoints = np.asarray(picked["points"]) if yolo_match else None
        outputs["YOLO"].append(confidence_packet(ref, frame, ypoints[:, :2] if yolo_match else None,
                                                  ypoints[:, 2] if yolo_match else None, chosen))
        hybrid_xy, hybrid_conf, timing = None, None, np.zeros(3)
        if box is not None:
            hybrid_xy, hybrid_conf, timing = infer(models["E2"], frame, cfg["size_hw"], expansion, box)
        hybrid_match = box is not None and match_detections(
            annotations, [{"score": picked["score"], "xyxy": box}], ycfg["evaluation"])[1] is not None
        outputs["E2_YOLO"].append(confidence_packet(ref, frame, hybrid_xy if hybrid_match else None,
                                                   hybrid_conf if hybrid_match else None, box))
        times.append([detect_time, *timing.tolist(), detect_time+timing.sum()])
        for name, model, crop in (("A",models["A"],None), ("B",models["B"],None),
                                  ("E2_annotated",models["E2"],jitter(gt,index) if scenario=="box_jitter" else gt)):
            xy, conf, _ = infer(model, frame, cfg["size_hw"], expansion, crop)
            outputs[name].append(confidence_packet(ref, frame, xy, conf, crop))
    return outputs, times


def intervals(outputs, check):
    a = outputs["B"]
    identity = [(r["id"], r["group"]) for r in a]
    groups = defaultdict(list)
    for i, (_, key) in enumerate(identity):
        groups[key].append(i)
    groups = list(groups.values())
    rng = np.random.default_rng(2026)
    samples = [[i for k in rng.integers(len(groups), size=len(groups)) for i in groups[k]] for _ in range(4000)]
    names = ("pck17", "pck12", "pck5", "oks", "rmse", "p99")
    def values(rows):
        if [(r["id"], r["group"]) for r in rows] != identity:
            raise ValueError("Validation pairing changed")
        vis, distance, scale, _ = arrays(rows)
        oks = np.array([r["oks"] for r in rows])
        result = []
        for n, idx in enumerate(samples):
            if n % 250 == 0:
                check()
            v, d = vis[idx]>0, distance[idx]
            hit = v & (d <= .1*scale[idx])
            err = d[np.isfinite(d)]
            result.append([*[hit[:, js].sum()/v[:, js].sum() for js in SUBSETS.values()],
                           oks[idx].mean(), np.sqrt((err**2).mean()) if len(err) else np.nan,
                           np.quantile(err,.99) if len(err) else np.nan])
        return np.asarray(result)
    baseline = values(a)
    return {"groups": len(groups), "replications": 4000, "vs_B": {
        k: {name: [float(v) if np.isfinite(v) else None for v in interval]
            for name, interval in zip(names, np.nanquantile(values(rows)-baseline,[.025,.975],axis=0).T,strict=True)}
        for k, rows in outputs.items() if k != "B"}}


def visuals(outputs, rows, case_ids, out):
    lookup = {r["sample_id"]: r for r in rows}
    files = []
    for index, ref in enumerate(outputs["B"]):
        if ref["id"] not in case_ids:
            continue
        frame = load_syrip(lookup[ref["id"]], SYRIP_AUDIT)[0]
        scale = 380/max(frame.shape[:2])
        base = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)
        panels = []
        for name, p in (("Ground truth", {**ref, "prediction":ref["xy"]}),
                        *((key,outputs[key][index]) for key in NAMES)):
            pane = base.copy()
            x,y,w,h = ref["box"]
            cv2.rectangle(pane, tuple(np.rint(np.array([x,y])*scale).astype(int)),
                          tuple(np.rint(np.array([x+w,y+h])*scale).astype(int)), (70,220,100), 1)
            if p["prediction"] is not None:
                for j, xy in enumerate(p["prediction"]):
                    dot = tuple(np.rint(np.array(xy)*scale).astype(int))
                    cv2.circle(pane,dot,3,(20,190,245),-1)
                    cv2.putText(pane,str(j),(dot[0]+3,dot[1]),cv2.FONT_HERSHEY_SIMPLEX,.32,(20,190,245),1)
            cv2.putText(pane,name,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
            panels.append(pane)
        path = out / f"comparison-{ref['id'].split(':')[-1]}.png"
        if not cv2.imwrite(str(path),cv2.hconcat(panels)):
            raise OSError(path)
        files.append(path.name)
    return files


@torch.inference_mode()
def isolated_benchmark(seed=2026):
    out = e2_destination(seed)
    cfg, meta, data = sealed_inputs(seed)
    rows = [r for r in data if r["corrected_role"]=="validation"]
    result = read_json(out/"comparison.json")
    saved = read_json(out/"run.json")
    model = initialize_model().eval()
    model.load_state_dict(load_checkpoint(out/"last.pt")["model"], strict=True)
    ycfg = settings()
    path = checked_path(ROOT, meta["yolo_reference_path"])
    if sha256(path) != meta["yolo_reference_sha256"]:
        raise ValueError("YOLO reference changed")
    detector, _ = load_model(path, ycfg, runtime_dir=out/".runtime")
    begun = monotonic()
    times, conditional = [], []
    for index, row in enumerate(rows[:4]+rows):
        guard(cfg, begun, 0, cfg["max_seconds"])
        frame = load_syrip(row, SYRIP_AUDIT)[0]
        started = monotonic()
        boxes = predict(detector, cv2.cvtColor(frame,cv2.COLOR_RGB2BGR), ycfg)[1]
        chosen = pick_detection(boxes, *frame.shape[1::-1], ycfg["evaluation"]["diagnostic_confidence"])
        detector_ms = (monotonic()-started)*1000
        stage = np.zeros(3)
        if chosen is not None:
            _, _, stage = infer(model,frame,cfg["size_hw"],saved["protocol"]["expansion"],chosen["xyxy"])
        if index>=4:
            times.append([detector_ms,(monotonic()-started)*1000])
            if chosen is not None:
                conditional.append(stage)
    timing = {}
    for keys, values in ((("yolo","hybrid"),times),(("crop","mobilenet","decode"),conditional)):
        for key, series in zip(keys,np.asarray(values).T,strict=True):
            timing[key] = {"p50_p95_ms":np.quantile(series,[.5,.95]).tolist(),
                           "fps":float(1000/series.mean()),"count":len(series)}
    result["isolated_cpu_benchmark"] = {"timing":timing,"peak_rss_mib":rss_mib(),
                                        "scope":"40 identical RGB arrays in memory; detector reused by the hybrid"}
    result["gates"]["hybrid_latency"] = timing["hybrid"]["p50_p95_ms"][1]<=saved["criteria"]["max_hybrid_p95_ms"]
    save_json(out/"comparison.json",result)
    print("Chronométrage CPU isolé",timing,"RSS Mio",rss_mib(),"critères",result["gates"],flush=True)


def main(seed=2026):
    out = e2_destination(seed)
    cfg, meta, data = sealed_inputs(seed)
    val = [r for r in data if r["corrected_role"]=="validation"]
    cfg["max_seconds"] = 2400
    started = monotonic()
    check = lambda: guard(cfg, started, 0, cfg["max_seconds"])
    historic = read_json(BASE/"syrip-transfer-v1-comparison/comparison.json")
    record = read_json(out/"run.json")
    if record["updates"] != 180:
        raise ValueError("Unequal budget. Use an explicitly matched epoch before comparison.")
    models = {}
    original = read_json(BASE/"syrip-next-preflight/verification.json")
    for label in ("A","B","E2"):
        model = initialize_model().eval()
        path = out/"last.pt"
        if label != "E2":
            directory = f"syrip-transfer-v1-{label}" if seed == 2026 else f"syrip-transfer-v1-seed-{seed}-{label}"
            path = BASE/directory/"last.pt"
            digest = (historic["checkpoints"][label]["last.pt"]["sha256"] if seed == 2026
                      else original["replication_checkpoints"][f"{seed}-{label}"]["last_sha256"])
            if sha256(path) != digest:
                raise ValueError("Reference checkpoint changed")
        state = load_checkpoint(path)
        model.load_state_dict(state["model"],strict=True)
        models[label] = model
    ycfg = settings()
    path = checked_path(ROOT,meta["yolo_reference_path"])
    if sha256(path)!=meta["yolo_reference_sha256"]:
        raise ValueError("YOLO reference changed")
    detector,_ = load_model(path,ycfg,runtime_dir=out/".runtime")
    light = read_json(ROOT/"configs/yolo_syrip/optimization.json")["simulated_light"]
    expansion = record["protocol"]["expansion"]
    stress = {}
    for scenario in ("clean","mild","strong","blur","background","occlusion","box_jitter"):
        outputs, times = run_condition(val,models,detector,ycfg,cfg,expansion,scenario,light,check)
        metrics = {k: report(v,k in {"A","B","E2_annotated"}) for k,v in outputs.items()}
        stress[scenario] = {k: {"pck": v["all_17"]["pck_box"]["0.1"],"oks":v["oks_mean"],
                                "rmse":v["all_17"]["rmse_px"],"coverage":v["pose_coverage"]} for k,v in metrics.items()}
        print("Robustesse",scenario,stress[scenario],flush=True)
        if scenario=="clean":
            clean, clean_rows, clean_times = metrics,outputs,np.asarray(times[2:])
    keys = ("yolo","crop","mobilenet","decode","hybrid")
    timing = {key: {"p50_p95_ms":np.quantile(series,[.5,.95]).tolist(),"fps":float(1000/series.mean())}
              for key, series in zip(keys, clean_times.T, strict=True)}
    bootstrap = intervals(clean_rows,check)
    critical = [name for name in COCO17 if name.split("_")[-1] in {"elbow","wrist","knee","ankle"}]
    e2, b, hybrid = (clean[k] for k in ("E2_annotated","B","E2_YOLO"))
    rules = record["criteria"]
    checks = {"pck": e2["all_17"]["pck_box"]["0.1"]-b["all_17"]["pck_box"]["0.1"]>=rules["min_pck_gain"],
              "paired_ci":bootstrap["vs_B"]["E2_annotated"]["pck17"][0]>0,
              "essential":all(e2["joint"][j]["pck_box"]["0.1"]>=b["joint"][j]["pck_box"]["0.1"]-rules["max_essential_pck_drop"] for j in critical),
              "rmse":e2["all_17"]["rmse_px"]<=b["all_17"]["rmse_px"]+rules["max_rmse_increase_px"],
              "p99":e2["all_17"]["p50_p90_p99_px"][2]<=b["all_17"]["p50_p90_p99_px"][2]+rules["max_p99_increase_px"],
              "outside":e2["outside_gt_box_labeled"]<=b["outside_gt_box_labeled"],
              "hybrid_latency":timing["hybrid"]["p50_p95_ms"][1]<=rules["max_hybrid_p95_ms"]}
    case_files = visuals(clean_rows,val,{c["sample_id"] for c in historic["example_cases"]},out)
    result = {"clean":clean,"bootstrap":bootstrap,"stress":stress,"timing":timing,
              "peak_rss_mib":rss_mib(),"memory_images_timing_count":len(clean_times), "gates":checks,
              "hybrid_no_detection":sum(r["crop_or_detection_xyxy"] is None for r in clean_rows["E2_YOLO"]),
              "hybrid_unmatched":sum(r["prediction"] is None and r["crop_or_detection_xyxy"] is not None for r in clean_rows["E2_YOLO"]),
              "historical_yolo_pipeline_ap":historic["yolo"]["pipeline_ap"],"cases":case_files,
              "checkpoint_bytes":{k:(out/k).stat().st_size for k in ("best.pt","last.pt")}}
    save_json(out/"comparison.json",result)
    save_json(out/"comparison_predictions.json",clean_rows)
    print("Comparaison",stress["clean"],"IC",bootstrap,"latence",timing,"critères",checks,"mémoire Mio",rss_mib(),flush=True)
    for name in COCO17:
        print(name, {k:{"mean_px":v["joint"][name]["mean_px"],"pck":v["joint"][name]["pck_box"]["0.1"]} for k,v in clean.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(2026, 2027, 2028), default=2026)
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    if args.timing_only:
        isolated_benchmark(args.seed)
    else:
        main(args.seed)
