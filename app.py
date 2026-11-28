from flask import Flask, render_template, request, jsonify, Response
import cv2
import os
import torch
import torch.nn.functional as F
import numpy as np
import time
import json
import subprocess
import traceback
import imageio_ffmpeg

# -------------------------------
# Flask setup
# -------------------------------
app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/output"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500MB

# -------------------------------
# Load Zero-DCE Model
# -------------------------------
from model.model import enhance_net_nopool

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Loading Zero-DCE model...")
dce_model = enhance_net_nopool().to(device)
dce_model.load_state_dict(torch.load("model/weights.pth", map_location=device))
dce_model.eval()
print("Model loaded successfully.")

# Global progress tracker
processing_status = {"progress": 0, "status": "idle", "stats": {}}

# -------------------------------
# Enhancement Functions
# -------------------------------
SHARP_KERNEL = torch.tensor(
    [[0.0, -1.0, 0.0],
     [-1.0, 5.5, -1.0],
     [0.0, -1.0, 0.0]], device=device, dtype=torch.float32
).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

clahe_obj = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def enhance_batch(frames, gamma=1.4):
    """Runs Zero-DCE + gamma + sharpening in a single batched tensor pass."""
    h, w = frames[0].shape[:2]
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4

    rgb_list = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    batch = torch.from_numpy(np.stack(rgb_list)).to(device)
    batch = batch.permute(0, 3, 1, 2).float() / 255.0

    if pad_h or pad_w:
        batch = F.pad(batch, (0, pad_w, 0, pad_h), mode="reflect")

    scale = 0.5 if device.type == "cpu" else 1.0

    with torch.inference_mode():
        out = dce_model(batch, fast_scale=scale)
        enhanced = out[1] if isinstance(out, tuple) else out
        enhanced = torch.clamp(enhanced, 1e-6, 1.0).pow(1.0 / gamma)
        enhanced = F.conv2d(enhanced, SHARP_KERNEL, padding=1, groups=3)

    enhanced = enhanced[:, :, :h, :w].clamp(0.0, 1.0)
    out_np = enhanced.permute(0, 2, 3, 1).mul(255).byte().cpu().numpy()
    return [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in out_np]


def denoise_and_clahe(frame):
    """Denoises L-channel and applies CLAHE in a single LAB conversion."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.bilateralFilter(l, d=5, sigmaColor=50, sigmaSpace=50)
    cl = clahe_obj.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)


# -------------------------------
# Improved Motion Detection
# (Gated MOG2 + 0.25x Optical Flow)
# -------------------------------
class MotionDetector:
    def __init__(self):
        self.fgbg = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False
        )
        self.prev_small_gray = None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.motion_count = 0

    def detect(self, frame, gray):
        annotated = frame.copy()
        detections = 0

        mog_mask = self.fgbg.apply(frame)
        mog_mask = cv2.morphologyEx(mog_mask, cv2.MORPH_OPEN, self.kernel)
        mog_mask = cv2.morphologyEx(mog_mask, cv2.MORPH_DILATE, self.kernel, iterations=2)

        small_gray = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)

        if self.prev_small_gray is not None and cv2.countNonZero(mog_mask) > 0:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_small_gray, small_gray, None,
                pyr_scale=0.5, levels=2, winsize=9,
                iterations=2, poly_n=5, poly_sigma=1.1, flags=0
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            small_flow_mask = (mag > 0.4).astype(np.uint8) * 255
            flow_mask = cv2.resize(
                small_flow_mask, (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )
            combined = cv2.bitwise_and(mog_mask, flow_mask)
        else:
            combined = mog_mask

        self.prev_small_gray = small_gray

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 1500:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if w < 25 or h < 25 or (w / h) > 6 or (w / h) < 0.15:
                continue

            detections += 1
            self.motion_count += 1

            if area > 15000:
                label, color = "Vehicle", (0, 100, 255)
            elif area > 5000:
                label, color = "Person", (0, 255, 0)
            else:
                label, color = "Object", (0, 220, 220)

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            text = f"{label} ({int(area)}px)"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x, y - th - 8), (x + tw + 6, y), color, -1)
            cv2.putText(annotated, text, (x + 3, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return annotated, detections > 0, detections


# -------------------------------
# HUD overlay
# -------------------------------
def draw_hud(frame, frame_num, fps, brightness_orig, brightness_enh, motion, detections):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    status_color = (0, 80, 255) if motion else (0, 200, 60)
    status_text = f"MOTION ALERT x{detections}" if motion else "CLEAR"

    info = (f"Frame:{frame_num}  FPS:{fps:.1f}  "
            f"Orig Lum:{brightness_orig:.0f}  "
            f"Enh Lum:{brightness_enh:.0f}  "
            f"Gain:{brightness_enh - brightness_orig:+.0f}")

    cv2.putText(frame, info, (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, status_text, (w - 230, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)

    if w > 640:
        mid = w // 2
        cv2.line(frame, (mid, 0), (mid, h), (255, 255, 255), 1)
        cv2.putText(frame, "ORIGINAL", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.putText(frame, "ENHANCED", (mid + 10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 150), 1)
    return frame


# -------------------------------
# Direct FFmpeg MP4 Writer
# -------------------------------
def open_ffmpeg_writer(mp4_path, width, height, fps):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-crf", "23",
        mp4_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


# -------------------------------
# Video Processing
# -------------------------------
def process_video(input_path, mp4_path):
    global processing_status

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open uploaded video file.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    target_w = max(2, (min(640, src_w) // 2) * 2)
    target_h = max(2, (int(src_h * target_w / src_w) // 2) * 2) if src_w > 0 else 480
    output_w = target_w * 2

    batch_size = 8 if device.type == "cuda" else 2
    ffmpeg_proc = open_ffmpeg_writer(mp4_path, output_w, target_h, src_fps)
    detector = MotionDetector()

    stats = {
        "total_frames": total_frames,
        "motion_frames": 0,
        "avg_brightness_orig": 0,
        "avg_brightness_enh": 0,
        "processing_time": 0,
    }

    frame_num = 0
    total_brightness_orig = 0.0
    total_brightness_enh = 0.0
    t_start = time.time()

    processing_status.update({
        "progress": 1,
        "current_frame": 0,
        "total_frames": total_frames,
        "status": "processing",
    })

    try:
        while True:
            batch_orig = []
            for _ in range(batch_size):
                ret, frame = cap.read()
                if not ret:
                    break
                batch_orig.append(cv2.resize(frame, (target_w, target_h)))

            if not batch_orig:
                break

            batch_enh = enhance_batch(batch_orig, gamma=1.4)

            for original, enhanced in zip(batch_orig, batch_enh):
                frame_num += 1
                enhanced = denoise_and_clahe(enhanced)

                gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
                gray_enh = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

                annotated, motion_detected, n_detections = detector.detect(enhanced, gray_enh)
                if motion_detected:
                    stats["motion_frames"] += 1

                b_orig = float(np.mean(gray_orig))
                b_enh = float(np.mean(gray_enh))
                total_brightness_orig += b_orig
                total_brightness_enh += b_enh

                elapsed = time.time() - t_start
                fps_live = frame_num / elapsed if elapsed > 0 else 0

                combined = cv2.hconcat([original, annotated])
                combined = draw_hud(combined, frame_num, fps_live,
                                    b_orig, b_enh, motion_detected, n_detections)

                ffmpeg_proc.stdin.write(combined.tobytes())

                pct = int((frame_num / max(total_frames, 1)) * 100) if total_frames > 0 else 50
                processing_status["progress"] = min(99, max(1, pct))
                processing_status["current_frame"] = frame_num

        processing_status["status"] = "converting"

    finally:
        cap.release()
        _, ffmpeg_err = ffmpeg_proc.communicate()

    if ffmpeg_proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encoding error: {ffmpeg_err.decode(errors='ignore')}")

    stats["processing_time"] = round(time.time() - t_start, 2)
    stats["avg_brightness_orig"] = round(total_brightness_orig / max(frame_num, 1), 1)
    stats["avg_brightness_enh"] = round(total_brightness_enh / max(frame_num, 1), 1)
    stats["brightness_gain"] = round(stats["avg_brightness_enh"] - stats["avg_brightness_orig"], 1)
    stats["motion_percent"] = round(stats["motion_frames"] / max(frame_num, 1) * 100, 1)
    stats["total_frames_processed"] = frame_num

    processing_status["progress"] = 100
    processing_status["stats"] = stats
    processing_status["status"] = "done"
    return mp4_path, stats


# -------------------------------
# Routes
# -------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    global processing_status
    processing_status = {"progress": 0, "status": "starting", "stats": {}}

    file = request.files.get("video")
    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    input_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    mp4_out = os.path.join(app.config["OUTPUT_FOLDER"], "output.mp4")

    file.save(input_path)

    if os.path.exists(mp4_out):
        os.remove(mp4_out)

    try:
        mp4_path, stats = process_video(input_path, mp4_out)
        return jsonify({
            "video_url": "/" + mp4_path.replace("\\", "/"),
            "stats": stats
        })
    except Exception as e:
        traceback.print_exc()
        processing_status["status"] = "error"
        processing_status["error"] = str(e)
        return jsonify({"error": str(e)}), 500


@app.route("/progress")
def progress():
    """SSE endpoint for live progress updates."""
    def stream():
        wait_tries = 0
        while processing_status.get("status") == "idle" and wait_tries < 25:
            time.sleep(0.2)
            wait_tries += 1

        while processing_status.get("status") not in ("done", "idle", "error"):
            yield f"data: {json.dumps(processing_status)}\n\n"
            time.sleep(0.2)
        yield f"data: {json.dumps(processing_status)}\n\n"

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    app.run(debug=True, threaded=True)
