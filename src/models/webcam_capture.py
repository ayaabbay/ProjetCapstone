"""Single camera, bounded buffering, and separate output/display timing."""

from collections import Counter, defaultdict
from queue import Empty
import resource
import sys
from threading import Event, Thread
from time import perf_counter, sleep

from .pose_stream import Latest, measured


def run_capture(camera, clock, pipeline, frames, emit, *, asynchronous=False, display=None, display_fps=15):
    incoming, outgoing = Latest(), Latest()
    stop, done = Event(), Event()
    errors, captures, completed, displayed_at = [], [], [], []
    samples = defaultdict(list)
    statuses = {name: Counter() for name in ("body_status", "face_status", "association_status",
                                             "body_tracking_status", "body_auxiliary_status","posture_counts")}
    detections = Counter()
    failed = 0
    show_after = 0.
    display_rate_skips = 0
    interrupted = 0

    def acquire():
        nonlocal failed
        consecutive = 0
        while not stop.is_set():
            started = perf_counter()
            ok, bgr = camera.read()
            captured = perf_counter()
            if ok:
                consecutive = 0
                captures.append(1000*(captured-started))
                yield started, captured, bgr, failed, len(captures)-1
                continue
            failed += 1
            consecutive += 1
            if consecutive >= 3:
                raise OSError("Three successive camera failures")
            sleep(.03)

    def process(item):
        nonlocal interrupted
        started, captured, raw, failures, index = item
        before = perf_counter()
        if interrupted != failures:
            pipeline.interrupt()
            interrupted = failures
        frame = clock.from_bgr(raw, captured, capture_index=index)
        ready = perf_counter()
        packet = pipeline(frame)
        serial_start = perf_counter()
        emit(packet)
        after = perf_counter()
        completed.append(after)
        samples["frame_queue_ms"].append(1000*(before-captured))
        samples["frame_wrap_ms"].append(1000*(ready-before))
        samples["capture_to_output_ms"].append(1000*(after-captured))
        samples["read_start_to_output_ms"].append(1000*(after-started))
        samples["json_and_output_ms"].append(1000*(after-serial_start))
        for stage, value in packet["timing"].items():
            if value is not None:
                samples[stage].append(value)
        for status in ("body_status", "face_status", "association_status"):
            statuses[status][packet[status]] += 1
        if (body := packet["body"]) is not None:
            statuses["body_tracking_status"][body["tracking_status"]] += 1
            statuses["posture_counts"][body["posture"]] += 1
            detections["body_detected_frames"] += body["body_detected"]
        elif (legacy := packet.get("legacy_pose")) is not None:
            statuses["body_tracking_status"][legacy["tracking"]] += 1
            detections["body_detected_frames"] += legacy["detection"] == "single_person_age_unknown"
        if (face := packet["face"]) is not None:
            detections["face_detected_frames"] += face["face_detected"]
        if (aux := packet["body_auxiliary"]) is not None:
            statuses["body_auxiliary_status"][aux["status"]] += 1
        detections["low_light_frames"] += packet["frame_quality"]["low_light"]
        return captured, frame.bgr, packet

    def draw(item):
        nonlocal show_after
        captured, bgr, packet = item
        begin = perf_counter()
        period = completed[-1]-completed[-2] if len(completed)>1 else None
        render_ms, gui_ms, quit_requested = display(bgr, packet, 1/period if period else 0., 1000*(begin-captured))
        now = perf_counter()
        displayed_at.append(now)
        samples["overlay_ms"].append(render_ms)
        samples["display_ms"].append(gui_ms)
        samples["capture_to_display_ms"].append(1000*(now-captured))
        show_after = begin+(1/display_fps if display_fps else 0.)
        if quit_requested:
            stop.set()

    def read_worker():
        try:
            for item in acquire():
                incoming.push(item)
        except Exception as exc:
            errors.append(exc)
            stop.set()

    def process_worker():
        try:
            while not stop.is_set() and len(completed) < frames:
                try:
                    item = incoming.pop(.1)
                except Empty:
                    continue
                result = process(item)
                if display is not None:
                    outgoing.push(result)
        except Exception as exc:
            errors.append(exc)
            stop.set()
        finally:
            done.set()

    if asynchronous:
        workers = [Thread(target=target, daemon=True) for target in (read_worker, process_worker)]
        for worker in workers:
            worker.start()
        pending = None
        try:
            while not stop.is_set():
                if display is None:
                    if done.wait(.1):
                        break
                    continue
                try:
                    item = outgoing.pop(.004)
                    display_rate_skips += int(pending is not None)
                    pending = item
                except Empty:
                    pass
                if pending is not None and (perf_counter() >= show_after or done.is_set()):
                    draw(pending)
                    pending = None
                if done.is_set() and pending is None and outgoing.slot.empty():
                    break
        finally:
            stop.set()
            for worker in reversed(workers):
                worker.join(timeout=2)
            if any(worker.is_alive() for worker in workers):
                raise OSError("A camera worker did not close")
        if errors:
            raise errors[0]
    else:
        for item in acquire():
            result = process(item)
            if display is not None:
                if perf_counter() >= show_after:
                    draw(result)
                else:
                    display_rate_skips += 1
            if len(completed) >= frames:
                break
    if not completed:
        raise OSError("No frames processed")

    def rate(times):
        return (len(times)-1)/(times[-1]-times[0]) if len(times)>1 else None

    stages = {"capture_read_ms": measured(captures[1:] or captures),
              **{key: measured(values[1:] or values) for key, values in samples.items()}}
    return {
        "source": "webcam", "frames": len(completed), "captured": len(captures), "capture_failures": failed,
        "pipeline": "async" if asynchronous else "sync", "parallel": pipeline.parallel,
        "fps_after_first": rate(completed), "display_fps": rate(displayed_at),
        "display_fps_limit": display_fps if display is not None else None,
        "displayed_frames": len(displayed_at), "capture_queue_replaced": incoming.replaced,
        "display_queue_replaced": outgoing.replaced, "display_rate_skips": display_rate_skips,
        "stage_p50_p95_ms": stages,
        "first_frame_ms": samples["read_start_to_output_ms"][0],
        "p50_p95_ms": {"capture_plus_output": stages["read_start_to_output_ms"],
                       "capture_to_output": stages["capture_to_output_ms"], "capture_read": stages["capture_read_ms"]},
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform=="darwin" else 2**10),
        **statuses, **dict.fromkeys(("body_detected_frames", "face_detected_frames", "low_light_frames"), 0),
        **detections,
    }
