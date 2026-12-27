from datetime import timedelta
import multiprocessing as mp
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from uniface.spoofing import MiniFASNet

DETECTOR_FILENAME = "yunet.onnx"
RECOGNIZER_FILENAME = "sface.onnx"

BASE_DIR = Path(__file__).resolve().parent
DETECTOR_PATH = BASE_DIR.parent / "models" / DETECTOR_FILENAME
RECOGNIZER_PATH = BASE_DIR.parent / "models" / RECOGNIZER_FILENAME
NPZ_PATH = BASE_DIR / "embeddings.npz"

SPOOF_CONFIDENCE = 0.85
RECOGNITION_THRESHOLD = 0.363


def _iter_embeddings(new_embedding, embeddings_list, recognizer):
    arr = np.asarray(embeddings_list, dtype=np.float32)
    candidates = [arr] if arr.ndim == 1 else arr
    scores = [
        recognizer.match(
            new_embedding,
            np.asarray(emb, dtype=np.float32),
            cv.FaceRecognizerSF_FR_COSINE,
        )
        for emb in candidates
    ]
    return float(np.max(scores)) if scores else -1.0


def analyze_video(
    video_path: str,
    stream_label: str,
    column_name: str,
    npz_path: str,
    detector_path: str,
    recognizer_path: str,
    frame_stride: int,
    out_queue: mp.Queue,
    show_preview: bool = False,
) -> None:
    """Single self-contained analysis function executed inside one worker process."""
    window_name = f"SATS Preview - {stream_label}"
    try:
        cv.setNumThreads(1)
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

        detector = cv.FaceDetectorYN.create(
            detector_path, "", (360, 360), score_threshold=0.8
        )
        recognizer = cv.FaceRecognizerSF.create(recognizer_path, "")
        spoofer = MiniFASNet()

        with np.load(npz_path) as data:
            enrolled_embeddings = data["embeddings"]
            student_ids = data["student_ids"]

        cap = cv.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Couldn't open {stream_label} video: {video_path}")

        fps = cap.get(cv.CAP_PROP_FPS) or 30.0
        events: list[tuple[str, str, float, int]] = []
        frame_idx = 0
        processed_frames = 0
        last_size: tuple[int, int] | None = None

        try:
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    break

                if frame_stride > 1 and (frame_idx % frame_stride) != 0:
                    frame_idx += 1
                    continue

                height, width = frame.shape[:2]
                if last_size != (width, height):
                    detector.setInputSize((width, height))
                    last_size = (width, height)

                _, faces = detector.detect(frame)
                vis_frame = frame.copy() if show_preview else None

                if faces is not None:
                    video_sec = frame_idx / fps
                    for face in faces:
                        x, y, box_w, box_h = face[:4].astype(int)
                        x1, y1 = max(0, x), max(0, y)
                        x2, y2 = min(width, x + box_w), min(height, y + box_h)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        bbox = np.array([int(x1), int(y1), int(x2), int(y2)], dtype=np.int32)
                        result = spoofer.predict(frame, bbox)
                        is_real = bool(result.is_real and result.confidence > SPOOF_CONFIDENCE)

                        if not is_real:
                            if vis_frame is not None:
                                cv.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                                cv.putText(
                                    vis_frame,
                                    f"SPOOF ({result.confidence:.2f})",
                                    (x1, max(20, y1 - 8)),
                                    cv.FONT_HERSHEY_SIMPLEX,
                                    0.55,
                                    (0, 0, 255),
                                    2,
                                )
                            continue

                        aligned = recognizer.alignCrop(frame, face)
                        new_emb = recognizer.feature(aligned).flatten()

                        best_index = -1
                        best_score = -1.0
                        for idx, emb_list in enumerate(enrolled_embeddings):
                            score = _iter_embeddings(new_emb, emb_list, recognizer)
                            if score > best_score:
                                best_score = score
                                best_index = idx

                        label = "UNKNOWN"
                        color = (0, 255, 255)
                        if best_index >= 0 and best_score > RECOGNITION_THRESHOLD:
                            student_id = str(student_ids[best_index])
                            events.append((student_id, column_name, video_sec, frame_idx))
                            label = f"{student_id} ({best_score:.2f})"
                            color = (0, 255, 0)

                        if vis_frame is not None:
                            cv.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                            cv.putText(
                                vis_frame,
                                label,
                                (x1, max(20, y1 - 8)),
                                cv.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                color,
                                2,
                            )

                if vis_frame is not None:
                    hud = f"{stream_label} | frame={frame_idx} | hits={len(events)}"
                    cv.putText(
                        vis_frame,
                        hud,
                        (12, 28),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )
                    cv.imshow(window_name, vis_frame)
                    if (cv.waitKey(1) & 0xFF) == ord("q"):
                        break

                processed_frames += 1
                # if processed_frames % 300 == 0:
                print(
                    f"[{stream_label}] frame={frame_idx} processed={processed_frames} hits={len(events)}",
                    flush=True,
                )
                frame_idx += 1
        finally:
            cap.release()
            if show_preview:
                cv.destroyWindow(window_name)

        out_queue.put(
            {
                "ok": True,
                "stream": stream_label,
                "column": column_name,
                "frames_processed": processed_frames,
                "events": events,
            }
        )
    except Exception as exc:
        out_queue.put({"ok": False, "stream": stream_label, "error": repr(exc)})


def trigger_two_core_analysis(
    video_in: str,
    video_out: str,
    frame_stride: int = 1,
    show_preview: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Launcher function that spawns two core processes calling analyze_video."""
    with np.load(NPZ_PATH) as data:
        student_ids = [str(s) for s in data["student_ids"]]

    record_in = pd.DataFrame(
        {"time_in": pd.Series([[] for _ in student_ids], index=student_ids, dtype=object)}
    )
    record_out = pd.DataFrame(
        {"time_out": pd.Series([[] for _ in student_ids], index=student_ids, dtype=object)}
    )

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    proc_in = ctx.Process(
        target=analyze_video,
        args=(
            video_in,
            "incoming",
            "time_in",
            str(NPZ_PATH),
            str(DETECTOR_PATH),
            str(RECOGNIZER_PATH),
            frame_stride,
            result_queue,
            show_preview,
        ),
    )
    proc_out = ctx.Process(
        target=analyze_video,
        args=(
            video_out,
            "outgoing",
            "time_out",
            str(NPZ_PATH),
            str(DETECTOR_PATH),
            str(RECOGNIZER_PATH),
            frame_stride,
            result_queue,
            False,  # keep outgoing headless to avoid dual-window GUI contention
        ),
    )

    proc_in.start()
    # proc_out.start()

    results = [result_queue.get(), result_queue.get()]

    proc_in.join()
    # proc_out.join()

    for res in results:
        if not res["ok"]:
            raise RuntimeError(f"{res['stream']} worker failed: {res['error']}")

        target = record_in if res["column"] == "time_in" else record_out
        col = res["column"]
        for student_id, _, video_sec, _ in res["events"]:
            if student_id in target.index:
                target.at[student_id, col].append(
                    str(timedelta(seconds=round(video_sec, 2)))
                )
        print(
            f"{res['stream']}: {res['frames_processed']} frames, {len(res['events'])} hits"
        )

    return record_in, record_out


if __name__ == "__main__":
    video_in = (
        "E:\\SLT Labs\\Group Projects\\Smart-Attendance-Tracker-System\\"
        "session-stagging-service\\footage-storage\\MnC26-IN\\"
        "MnC26-IN_20261226_155502_067475.mp4"
    )
    video_out = (
        "E:\\SLT Labs\\Group Projects\\Smart-Attendance-Tracker-System\\"
        "session-stagging-service\\footage-storage\\CSE203-IN\\"
        "CSE203-IN_20261226_055233_779132.mp4"
    )
    frame_stride = int(os.environ.get("FRAME_STRIDE", "1"))
    show_preview = True

    record_in, record_out = trigger_two_core_analysis(
        video_in,
        video_out,
        frame_stride,
        show_preview=show_preview,
    )

    print("Incoming records:")
    print(record_in)
    print("Outgoing records:")
    print(record_out)

    out_dir = BASE_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    record_in.to_json(out_dir / "record_in.json", orient="index")
    record_out.to_json(out_dir / "record_out.json", orient="index")