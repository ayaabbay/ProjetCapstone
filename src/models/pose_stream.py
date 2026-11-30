"""Single-slot capture and display mailboxes for the macOS webcam."""

import json
from queue import Empty, Full, Queue
import resource
import sys
from threading import Event, Thread
from time import perf_counter, sleep

import cv2
import numpy as np


class Latest:
    def __init__(self):
        self.slot = Queue(maxsize=1)
        self.replaced = 0

    def push(self, item):
        while True:
            try:
                self.slot.put_nowait(item)
                return
            except Full:
                try:
                    self.slot.get_nowait()
                    self.replaced += 1
                except Empty:
                    continue

    def pop(self, timeout=0):
        return self.slot.get(timeout=timeout)


def measured(values):
    return np.quantile(values,[.5,.95]).tolist() if values else None


def webcam_async(capture, pipeline, args, draw):
    incoming, outgoing = Latest(), Latest()
    stop, done = Event(), Event()
    failures = []
    captured, processed, displayed, skipped_display, failed_reads = 0,0,0,0,0
    start = perf_counter()
    read_times, pose_times, inferences, display_ages, render_times, gui_times, completed = [],[],[],[],[],[],[]

    def acquisition():
        nonlocal captured,failed_reads
        consecutive = 0
        try:
            while not stop.is_set() and not done.is_set():
                begun = perf_counter()
                ok,frame = capture.read()
                now = perf_counter()
                if not ok:
                    failed_reads += 1
                    consecutive += 1
                    if consecutive>=3:
                        failures.append(OSError("Three consecutive webcam capture failures"))
                        stop.set()
                    sleep(.03)
                    continue
                consecutive = 0
                captured += 1
                read_times.append(1000*(now-begun))
                incoming.push((captured,now,frame,failed_reads))
        except Exception as error:
            failures.append(error)
            stop.set()

    def inference():
        nonlocal processed
        interruption = 0
        try:
            while not stop.is_set() and processed<args.frames:
                try:
                    number,timestamp,frame,read_failures = incoming.pop(.1)
                except Empty:
                    continue
                if read_failures!=interruption:
                    pipeline.interrupt()
                    interruption = read_failures
                pose = pipeline.process_bgr(frame,timestamp-start)
                end = perf_counter()
                completed.append(end)
                pose_times.append(1000*(end-timestamp))
                inferences.append(pose["inference_ms"])
                period = completed[-1]-completed[-2] if len(completed)>1 else None
                pose.update(frame=processed,capture_index=number,clock="capture_session",
                            read_to_output_ms=pose_times[-1],stream_fps=1/period if period else None)
                print(json.dumps(pose,allow_nan=False),flush=True)
                processed += 1
                outgoing.push((timestamp,frame,pose))
        except Exception as error:
            failures.append(error)
            stop.set()
        finally:
            done.set()

    workers = [Thread(target=acquisition,daemon=True),Thread(target=inference,daemon=True)]
    for thread in workers:
        thread.start()
    pending = None
    next_render = 0.
    try:
        while not stop.is_set():
            try:
                latest = outgoing.pop(.004)
                skipped_display += pending is not None
                pending = latest
            except Empty:
                pass
            now = perf_counter()
            if pending is not None and (now>=next_render or done.is_set()):
                timestamp,frame,pose = pending
                pending = None
                begun = perf_counter()
                image = draw(frame,pose,pose["stream_fps"] or 0.,1000*(begun-timestamp),compact=args.overlay=="compact")
                rendered = perf_counter()
                cv2.imshow("NANNYCARE pose",image)
                key = cv2.waitKey(1)&255
                end = perf_counter()
                next_render = begun+(1/args.display_fps if args.display_fps else 0)
                render_times.append(1000*(rendered-begun))
                gui_times.append(1000*(end-rendered))
                display_ages.append(1000*(end-timestamp))
                displayed += 1
                if key in (27,ord("q")):
                    break
            if done.is_set() and pending is None and outgoing.slot.empty():
                break
    finally:
        stop.set()
        for thread in reversed(workers):
            thread.join(timeout=2)
        if any(thread.is_alive() for thread in workers):
            raise OSError("An OpenCV worker did not close")
    if failures:
        raise failures[0]
    if not processed:
        raise OSError("No webcam frames processed")
    elapsed = completed[-1]-completed[0]
    return {"source":"webcam","pipeline":"async","overlay":args.overlay,"display_fps_limit":args.display_fps,
            "frames":processed,"captured":captured,"displayed_frames":displayed,"failed_reads":failed_reads,
            "capture_queue_replaced":incoming.replaced,"display_queue_replaced":outgoing.replaced,
            "display_rate_skips":skipped_display,"fps":(processed-1)/elapsed if elapsed>0 else None,
            "display_fps":displayed/(perf_counter()-start),"p50_p95_ms":measured(pose_times[1:] or pose_times),
            "capture_to_display_submission_p50_p95_ms":measured(display_ages[1:] or display_ages),
            "steady_stage_p50_p95_ms":{"capture_read":measured(read_times[1:]),"inference":measured(inferences[1:]),
                                       "overlay":measured(render_times),"gui":measured(gui_times)},
            "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 2**10)}
