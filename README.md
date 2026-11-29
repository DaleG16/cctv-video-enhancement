# 🌙 NightVision AI — Intelligent Low-Light CCTV Enhancement

> **Deep Learning + Computer Vision for Forensic Video Enhancement**  
> Restore clarity in darkness using Zero-DCE neural networks, optimized image processing, and hybrid motion detection.

![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)

---

## 📋 Overview

**NightVision AI** is a **Flask web application** designed for law enforcement and forensic investigation teams to enhance low-light CCTV footage. It combines deep learning with classical digital image processing in a low-latency video pipeline:

- **Zero-DCE (Batched)** — Deep learning brightness enhancement without noise amplification
- **Fused Gamma & Sharpening** — GPU/tensor-level brightness normalization ($\gamma = 1.4$) and 2D edge sharpening
- **Luminance Bilateral Denoising + CLAHE** — Single-pass LAB color space noise reduction and adaptive contrast enhancement
- **Gated MOG2 + Optical Flow** — Hybrid motion detection that skips static scenes to identify suspects and vehicles
- **Direct FFmpeg MP4 Streaming** — Zero-copy raw frame piping to H.264 MP4 with real-time HUD overlay

### Key Features

✨ **Optimized Enhancement Pipeline**

- Batched Zero-DCE deep learning enhancement (with half-resolution curve estimation on CPU)
- Fused Gamma correction (γ = 1.4) and 2D edge sharpening in PyTorch
- Edge-preserving bilateral denoising on the LAB luminance (`L`) channel
- CLAHE adaptive contrast enhancement

🎯 **Hybrid Motion Detection**

- MOG2 background subtraction
- Gated, `0.25x` downscaled Farnebäck optical flow confirmation (skips static frames & reduces false positives)
- Classification: Vehicle, Person, Object
- Aspect ratio and contour area filtering (removes thin artifacts)

📊 **Real-Time Analytics**

- Live per-frame progress tracking (`1%–100%`)
- Brightness gain calculation
- Motion percentage metrics
- Processing time and live FPS statistics
- Side-by-side original vs. enhanced comparison

🎨 **Modern UI**

- Cyberpunk-inspired dark theme
- Server-Sent Events (SSE) live progress streaming
- Drag-and-drop file upload
- Interactive stats dashboard
- System activity log

---

## 📷 Screenshots

### Landing Page (Top)

![Landing Page Top](images/landing_page_top.png)

---

### Landing Page (Bottom)

![Landing Page Bottom](images/landing_page_bottom.png)

---

### Output Comparison 1

![Output Comparison 1](images/output_comparison1.png)

---

### Output Comparison 2

![Output Comparison 2](images/output_comparison2.png)

---

### Analysis Dashboard

![Analysis Dashboard](images/analysis_stats.png)

---

### System Log

![System Log](images/systemlog.png)

---

## 🛠️ Tech Stack

| Component      | Technology                                      |
| -------------- | ----------------------------------------------- |
| **Backend**    | Flask + PyTorch 2.0+                            |
| **Frontend**   | HTML5, CSS3, Vanilla JS (SSE)                   |
| **CV/DL**      | OpenCV 4.x, PyTorch, NumPy                      |
| **Video Pipe** | FFmpeg (`imageio-ffmpeg` rawvideo `stdin` pipe) |
| **Server**     | Python 3.8+, Gunicorn (`gthread`)               |

---

## 📁 Project Structure

```text
cctv-video-enhancement/
├── app.py                      # Flask backend (batched pipeline, FFmpeg pipe & SSE routes)
├── requirements.txt            # Python dependencies
├── .gitignore
├── LICENSE
├── README.md
│
├── images/
│   ├── landing_page_top.png
│   ├── landing_page_bottom.png
│   ├── output_comparison1.png
│   ├── output_comparison2.png
│   ├── analysis_stats.png
│   └── systemlog.png
│
├── model/
│   ├── model.py                # Zero-DCE architecture (enhance_net_nopool with fast_scale)
│   └── weights.pth             # Pre-trained weights
│
├── static/                     # Static assets
│   ├── css/
│   │   └── style.css           # Cyberpunk UI styling
│   ├── js/
│   │   └── main.js             # Frontend logic (file upload, SSE, video player)
│   ├── uploads/                # Temp folder for uploaded videos (auto-created)
│   └── output/                 # Processed MP4 videos (auto-created)
│
└── templates/
    └── index.html              # HTML template (rendered by Flask)
```

---

## 🚀 Installation & Setup

### Prerequisites

- **Python 3.8+**
- **CUDA 11.8+** (optional, for GPU acceleration)
- **FFmpeg** (automatically bundled via `imageio-ffmpeg`, or installed system-wide)

### Step 1: Clone the Repository

```bash
git clone https://github.com/DaleG16/cctv-video-enhancement.git
cd cctv-video-enhancement
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**For GPU support (CUDA 11.8):**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

**For CPU only:**

```bash
pip install torch
```

### Step 3: FFmpeg (Optional System Install)

`imageio-ffmpeg` automatically supplies an FFmpeg binary out of the box. If you prefer a system-wide installation:

**macOS (Homebrew):**

```bash
brew install ffmpeg
```

**Windows (Chocolatey):**

```bash
choco install ffmpeg
```

### Model Weights

The pretrained **Zero-DCE** model weights (`model/weights.pth`) are already included in this repository. No additional download is required.

### Step 4: Run the Application

**Local Development:**

```bash
python app.py
```

**Production (Gunicorn with SSE Threading):**

```bash
gunicorn app:app --bind 0.0.0.0:5000 --workers 1 --threads 4 --worker-class gthread --timeout 250
```

Navigate to: **http://localhost:5000**

---

## 💻 Usage

### Basic Workflow

1. **Upload**: Drag-and-drop a video file (MP4, AVI, MOV, MKV) — max 500MB
2. **Process**: Click **ENHANCE & ANALYZE**
3. **Monitor**: Watch live per-frame progress (`0–100%`) with pipeline stage chips
4. **Review**: View side-by-side comparison with luminance and motion stats
5. **Download**: Save the browser-ready enhanced H.264 MP4 video

### Supported Formats

- **Input:** MP4, AVI, MOV, MKV (any OpenCV-compatible format)
- **Output:** MP4 (`libx264`, `yuv420p`, `+faststart`)
- **Max Size:** 500MB

### Example Output

The processed video shows:

- **Left half**: Original (low-light) footage
- **Right half**: Enhanced footage with motion detection bounding boxes
- **HUD overlay**: Frame count, live FPS, original/enhanced luminance, brightness gain, and motion alert status

---

## 📊 Processing Pipeline

```text
INPUT VIDEO
    ↓
[1] Batch Frame Prep          → Resize to even dims & stack mini-batches (2 CPU / 8 GPU)
    ↓
[2] Zero-DCE Enhancement      → Deep learning brightness boost (8-curve output)
    ↓
[3] Gamma & Sharpening        → Fused PyTorch pass (γ=1.4 + 2D sharpening kernel)
    ↓
[4] Bilateral Denoising       → Edge-preserving denoising on LAB L-channel
    ↓
[5] CLAHE Enhancement         → Adaptive contrast equalization on LAB L-channel
    ↓
[6] Motion Detection          → Gated MOG2 + 0.25x Farnebäck optical flow hybrid
    ↓
[7] HUD Rendering             → Live FPS, luminance metrics & motion alerts
    ↓
[8] Side-by-Side Composition  → Original vs. Enhanced frame concatenation
    ↓
[9] Direct FFmpeg MP4 Pipe    → Zero-copy rawvideo stream to H.264 MP4 (+faststart)
    ↓
OUTPUT VIDEO (.mp4)
```

---

## ⚙️ Configuration

### Adjustable Parameters (in `app.py`)

#### Batched Enhancement & Sharpening

```python
# Gamma & 2D sharpening fused in PyTorch (enhance_batch)
batch_enh = enhance_batch(batch_orig, gamma=1.4)

# Sharpening kernel (center weight 5.5; lower to 4.5 for softer edges)
SHARP_KERNEL = torch.tensor(
    [[0.0, -1.0, 0.0],
     [-1.0, 5.5, -1.0],
     [0.0, -1.0, 0.0]], device=device, dtype=torch.float32
).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
```

#### Luminance Denoising & CLAHE

```python
# Single LAB conversion: denoise L-channel only + apply CLAHE
clahe_obj = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
l = cv2.bilateralFilter(l, d=5, sigmaColor=50, sigmaSpace=50)
cl = clahe_obj.apply(l)
```

#### Hybrid Motion Detection

```python
# MOG2 background subtractor
fgbg = cv2.createBackgroundSubtractorMOG2(
    history=300,           # Number of frames in background history
    varThreshold=40,       # Sensitivity to foreground changes
    detectShadows=False
)

# Downscaled (0.25x) optical flow magnitude threshold
small_flow_mask = (mag > 0.4).astype(np.uint8) * 255

# Minimum contour area (pixels)
if area < 1500: continue  # Filter small noise

# Object classification by contour area
if area > 15000: label = "Vehicle"      # Large objects
elif area > 5000: label = "Person"      # Medium objects
else: label = "Object"                  # Small objects
```

#### Video Output & Batch Size

```python
# Even dimensions required for libx264 yuv420p
target_w = max(2, (min(640, src_w) // 2) * 2)

# Mini-batch size (8 on CUDA GPU, 2 on CPU)
batch_size = 8 if device.type == "cuda" else 2

# H.264 quality in open_ffmpeg_writer (0–51, lower = higher quality)
"-preset", "veryfast", "-crf", "23"
```

---

## 📈 Performance Optimizations

| Optimization | Implementation | Impact |
| :--- | :--- | :--- |
| **Batched Tensor Fusion** | Runs Zero-DCE, gamma correction, and 2D sharpening in one PyTorch pass | Eliminates per-frame CPU/GPU memory roundtrips |
| **Zero-DCE++ Curve Scaling** | Estimates lighting curves at `0.5x` resolution on CPU (`fast_scale=0.5`) | Cuts CNN FLOPs by ~75% with identical `weights.pth` |
| **L-Channel Denoising** | Bilateral filtering applied only to the LAB `L` channel alongside CLAHE | ~3x faster denoising while preserving color fidelity |
| **Gated `0.25x` Optical Flow** | Skips Farnebäck flow on static frames; downscales active frames by 4x | Cuts motion-tracking CPU overhead by up to 10x |
| **Direct FFmpeg `stdin` Pipe** | Streams raw `bgr24` frames directly to H.264 MP4 | Eliminates intermediate `.avi` disk writes & re-encoding |

_Benchmarked on an ASUS TUF Gaming A17 (AMD Ryzen 7 4800H, NVIDIA GeForce RTX 3050 Laptop GPU) as well as CPU-only cloud containers (~10+ FPS). Actual throughput varies with input resolution and hardware._

---

## 🐛 Troubleshooting


### Issue: Video upload fails with `413` error

**Solution:** Max file size is 500MB. Increase `app.config["MAX_CONTENT_LENGTH"]` in `app.py` if needed.

### Issue: Slow processing on CPU

**Solution:** Ensure `fast_scale=0.5` is active on CPU, or reduce `target_w`:

```python
target_w = max(2, (min(480, src_w) // 2) * 2)  # Lower resolution = faster
```

### Issue: Motion detection too sensitive

**Solution:** Increase the minimum contour area or optical flow threshold in `MotionDetector`:

```python
if area < 2500: continue                              # Increase from 1500
small_flow_mask = (mag > 0.6).astype(np.uint8) * 255  # Increase from 0.4
```

---

## 🔬 Model Details

### Zero-DCE (Zero-Reference Deep Curve Estimation)

- **Research Paper:** [Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation](https://arxiv.org/abs/2001.06826)
- **Architecture:** Lightweight 7-layer symmetric CNN (`enhance_net_nopool`) predicting 24 pixel-wise higher-order curve parameter maps across 8 iterations.
- **Input:** Mini-batch RGB video frames normalized to `[0, 1]`.
- **Output:** Enhanced video frames (`out[1]`) with boosted brightness and preserved structural details.
- **Advantage:** Requires zero paired training data and supports multi-scale curve estimation (`fast_scale`) for real-time CPU/GPU deployment.

### Training Data

The pretrained Zero-DCE model used in this project was originally trained on low-light image datasets, including:

- LOL dataset (Low-Light)
- 500 real-world low-light scenes
- 500 synthetic paired examples

---

## 📝 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.


---


### Areas for Contribution

-  Batch processing (multiple videos)
-  REST API endpoint for integration
-  Docker containerization
  
---

## 📚 References

1. **Zero-DCE**: Li et al. (2020) — [arXiv:2001.06826](https://arxiv.org/abs/2001.06826)
2. **MOG2**: Zivkovic et al. — [IEEE Trans. PAMI](https://ieeexplore.ieee.org/)
3. **Optical Flow**: Farnebäck (2003) — [CVPR](https://www.diva-portal.org/smash/record.jsf?pid=diva2:273589)
4. **CLAHE**: Zuiderveld (1994) — [Graphics Gems IV](https://www.graphicsgems.org/)

---

## 👤 Author

**Dale Chris**  
Problem-Based Learning Project  
For Law Enforcement & Forensic Investigation
