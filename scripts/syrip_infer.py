"""Run the local NANNYCARE pose prototype on an image, video or RGB webcam."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, sleep

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import require_local, sha256
from src.data.syrip_finetuning import run_directory
from src.models.operational_pose import CONFIG, EDGES, OperationalPose
from src.models.pose_stream import measured, webcam_async


def approved_source(path, video=False):
    path = Path(path)
    source = path.resolve(strict=True)
    protected = (ROOT/"Data", ROOT/"reports")
    for item in (path.absolute(), source):
        if item.is_relative_to(ROOT) and any(
                part.lower().startswith(("test", "validate_infant", "person_keypoints_validate"))
                for part in item.relative_to(ROOT).parts):
            raise ValueError("Reserved paths are unavailable for prototype inference")
    if any(candidate.is_relative_to(root) for root in protected for candidate in (path.absolute(),source)):
        from src.data.syrip_release import released_rows
        if not video:
            rows = released_rows("train") + released_rows("validation")
            for row in rows:
                if path.absolute()==source==ROOT/"Data/syrip"/row["image"] and sha256(source)==row["sha256"]:
                    return source
        raise ValueError("Project data inputs must be qualified real SyRIP train/validation images")
    require_local(source)
    return source


def read_image(path):
    path = approved_source(path)
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if frame is None:
        raise ValueError(f"Cannot decode image: {path}")
    return frame


class VideoClock:
    def __init__(self,fps):
        self.period = 1/fps if np.isfinite(fps) and fps>0 else 1/30
        self.previous = None

    def timestamp(self,milliseconds):
        pts = milliseconds/1000
        if self.previous is None:
            self.previous = pts if np.isfinite(pts) and pts>=0 else 0.
        elif np.isfinite(pts) and pts>self.previous:
            self.previous = pts
        else:
            self.previous += self.period
        return self.previous


def draw(frame, pose, fps=None, latency=None, *, compact=False):
    scale = min(1.,640/frame.shape[1]) if compact else 1.
    canvas = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else frame.copy()
    def pixel(coords):
        return tuple(np.rint(np.asarray(coords)*scale).astype(int))
    if pose["box_xyxy"] is not None:
        box = pose["box_xyxy"]
        cv2.rectangle(canvas,pixel(box[:2]),pixel(box[2:]),(240,210,80),2)
    points = pose["joints"]
    for i,j in EDGES:
        a,b = points[i],points[j]
        if a["state"]==b["state"]=="observed":
            cv2.line(canvas,pixel(a["xy"]),pixel(b["xy"]),(220,170,55),2)
    for p in points:
        xy = p["xy"] if p["xy"] is not None else p["raw_xy"]
        if xy is not None:
            color = {"observed":(70,220,120),"held":(45,180,240),"missing":(80,80,230)}[p["state"]]
            cv2.circle(canvas,pixel(xy),3,color,-1 if p["state"]=="observed" else 1)
    h,w = canvas.shape[:2]
    cv2.rectangle(canvas,(0,0),(w,min(78,h)),(24,24,24),-1)
    lines = [f'{pose["detection"]} | {pose["tracking"]}',
             f'{pose["usable_joints"]}/17 points observables | vert observe, jaune maintenu, rouge incertain']
    if fps is not None:
        lines.append(f'{fps:.1f} FPS | {latency:.1f} ms lecture et rendu')
    if pose.get("movement_level") not in (None,"unknown"):
        lines[0] += f' | mouvement {pose["movement_level"]}'
    for i,line in enumerate(lines):
        cv2.putText(canvas,line,(8,18+22*i),cv2.FONT_HERSHEY_SIMPLEX,max(.29,min(.48,w/1350)),(235,240,245),1,cv2.LINE_AA)
    return canvas


def stream(camera, pipeline, args):
    clock = VideoClock(camera.get(cv2.CAP_PROP_FPS))
    start = perf_counter()
    delays, intervals = [], []
    previous_end = None
    failures = 0
    frames = 0
    captured_at = None
    read_times, look_times, gui_times, inference_times, display_ages = [],[],[],[],[]
    display_fps = getattr(args,"display_fps",0)
    compact = getattr(args,"overlay","full")=="compact"
    next_draw = 0.
    reset = getattr(pipeline,"interrupt",pipeline.tracker.clear)
    while frames < args.frames:
        begin = perf_counter()
        ok, frame = camera.read()
        now = perf_counter()
        if not ok:
            if args.video is not None:
                # OpenCV reports EOF and corrupt frames through the same return value.
                expected = camera.get(cv2.CAP_PROP_FRAME_COUNT)
                if expected>0 and frames<expected-1:
                    print(f"Decodage interrompu avant la fin estimee: {frames}/{expected:.0f}",file=sys.stderr)
                    print(json.dumps({"schema":"nannycare.pose.v1","event":"decode_interrupted",
                                      "timestamp_s":clock.previous,"tracking":"reset"}),flush=True)
                reset()
                break
            if failures==0:
                reset()
                print(json.dumps({"schema":"nannycare.pose.v1","event":"capture_interrupted",
                                  "timestamp_s":perf_counter()-start,"tracking":"reset"}),flush=True)
            failures += 1
            if failures>=3:
                break
            sleep(.03)
            continue
        failures = 0
        timestamp = (clock.timestamp(camera.get(cv2.CAP_PROP_POS_MSEC)) if args.video is not None else now-start)
        captured_at = now
        read_times.append(1000*(now-begin))
        pose = pipeline.process_bgr(frame,timestamp)
        inference_times.append(pose["inference_ms"])
        key = -1
        render_at = perf_counter()
        if args.render or (args.show and render_at>=next_draw):
            image = draw(frame,pose,1000/np.mean(intervals[-20:]) if intervals else 0.,
                         delays[-1] if delays else pose["inference_ms"],compact=compact)
            overlay_end = perf_counter()
            look_times.append(1000*(overlay_end-render_at))
            if args.show:
                cv2.imshow("NANNYCARE pose",image)
                key = cv2.waitKey(1)&255
                submitted = perf_counter()
                gui_times.append(1000*(submitted-overlay_end))
                display_ages.append(1000*(submitted-captured_at))
                next_draw = render_at+(1/display_fps if display_fps else 0)
        delay = 1000*(perf_counter()-begin)
        fps = 1000/float(np.mean(intervals[-20:])) if intervals else None
        print(json.dumps({**pose,"frame":frames,"clock":"video_pts_or_fps" if args.video is not None else "capture_session",
                          "read_to_output_ms":delay,"stream_fps":fps},allow_nan=False),flush=True)
        ended = perf_counter()
        frames += 1
        if previous_end is not None:
            intervals.append(1000*(ended-previous_end))
        previous_end = ended
        delays.append(delay)
        if key in (27,ord("q")):
            break
    if not frames or failures>=3:
        raise OSError(f"Capture failed after {frames} frames")
    steady = delays[1:] or delays
    print(json.dumps({"frames":frames,"source":"webcam" if args.webcam is not None else "video",
                      "rendered":args.show or args.render,"displayed":args.show,
                      "p50_p95_ms":np.quantile(steady,[.5,.95]).tolist(),
                      "pipeline":"sync","overlay":"compact" if compact else "full","display_fps_limit":display_fps,
                      "displayed_frames":len(display_ages),"capture_queue_replaced":0,
                      "display_rate_skips":frames-len(display_ages) if args.show else 0,
                      "capture_to_display_submission_p50_p95_ms":measured(display_ages[1:] or display_ages),
                      "steady_stage_p50_p95_ms":{"capture_read":measured(read_times[1:]),"inference":measured(inference_times[1:]),
                                                 "overlay":measured(look_times[1:] or look_times),"gui":measured(gui_times[1:] or gui_times)},
                      "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 2**10),
                      "first_ms":delays[0],"fps":1000/float(np.mean(intervals)) if intervals else None}),
          file=sys.stderr,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image",type=Path)
    source.add_argument("--video",type=Path)
    source.add_argument("--webcam",type=int,metavar="INDEX")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--baseline",type=Path)
    weights.add_argument("--finetuned",type=Path)
    parser.add_argument("--resolution", type=int, choices=(320, 480, 640))
    parser.add_argument("--frames",type=int,default=300)
    parser.add_argument("--show",action="store_true",help="Afficher localement. Q ou Échap pour quitter.")
    parser.add_argument("--render",action="store_true",help="Calculer la surimpression sans ouvrir de fenêtre.")
    parser.add_argument("--preview-run")
    parser.add_argument("--filter",choices=("ema","one_euro"))
    parser.add_argument("--pipeline",choices=("sync","async"),default=None)
    parser.add_argument("--display-fps",type=float,default=None,help="0 affiche tous les résultats disponibles.")
    parser.add_argument("--overlay",choices=("full","compact"),default=None)
    args = parser.parse_args()
    if args.frames<1 or (args.webcam is not None and args.webcam<0):
        parser.error("Invalid frame limit or camera index")
    if args.preview_run and args.image is None:
        parser.error("--preview-run requires --image")
    if args.display_fps is not None and (not np.isfinite(args.display_fps) or args.display_fps<0):
        parser.error("Invalid display rate")
    args.pipeline = args.pipeline or ("async" if args.webcam is not None and args.show else "sync")
    if args.pipeline=="async" and (args.webcam is None or not args.show or args.render):
        parser.error("The asynchronous path requires --webcam and --show")
    args.display_fps = args.display_fps if args.display_fps is not None else (15. if args.pipeline=="async" else 0.)
    args.overlay = args.overlay or ("compact" if args.pipeline=="async" else "full")
    policy = json.loads(CONFIG.read_text())
    if args.resolution is not None:
        policy["resolution"] = args.resolution
    if args.filter:
        policy["tracking"]["method"] = args.filter
    if args.baseline or args.finetuned:
        from src.data.syrip_finetuning import settings
        checkpoint = (args.baseline or args.finetuned).resolve(strict=True)
        policy["checkpoint"] = str(checkpoint.relative_to(ROOT))
        policy["sha256"] = (settings()["weights"]["sha256"] if args.baseline else
                            json.loads((checkpoint.parent/"run.json").read_text())["checkpoints"][checkpoint.name])
        policy["baseline"] = bool(args.baseline)
    with redirect_stdout(sys.stderr):
        pipeline = OperationalPose(policy)
    try:
        if args.image is not None:
            frame = read_image(args.image)
            pose = pipeline.process_bgr(frame,0.)
            if args.preview_run or args.show:
                image = draw(frame,pose)
                if args.preview_run:
                    path = run_directory(args.preview_run)/"preview.png"
                    if not cv2.imwrite(str(path),image):
                        raise OSError(path)
                if args.show:
                    cv2.imshow("NANNYCARE pose",image)
                    cv2.waitKey(0)
            print(json.dumps(pose,allow_nan=False))
            return
        capture = (cv2.VideoCapture(str(approved_source(args.video,video=True))) if args.video
                   else cv2.VideoCapture(args.webcam,cv2.CAP_AVFOUNDATION))
        try:
            if not capture.isOpened():
                raise OSError("Source unavailable. For webcam, check the device index and macOS camera permission.")
            if args.pipeline=="async":
                print(json.dumps(webcam_async(capture,pipeline,args,draw)),file=sys.stderr,flush=True)
            else:
                stream(capture,pipeline,args)
        finally:
            capture.release()
    finally:
        if args.show:
            cv2.destroyAllWindows()


if __name__=="__main__":
    main()
