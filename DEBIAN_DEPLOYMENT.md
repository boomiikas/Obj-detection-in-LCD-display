# Arduino UNO Q (Qualcomm QRB2210) Deployment Guide

This folder contains the complete, modular source code and pre-exported ONNX models ready for deployment on the **Arduino UNO Q** running **Debian Linux**.

---

## 1. Directory Structure

Ensure the following files are copied to the board (do NOT copy `venv` or `__pycache__` from your Windows laptop):

*   `main.py` - Core entry point.
*   `detector.py` - YOLOv8n detector.
*   `depth_estimator.py` - Monocular depth estimator.
*   `renderer.py` - Drawing annotations & performance HUD.
*   `utils.py` - Calibration tracker, liveness frame queue, dashboard hooks.
*   `requirements.txt` - Python dependencies list.
*   `calibration.json` - Current calibration settings.
*   `yolov8n.onnx` - Exported object detection model.
*   `depth_anything_v2_small.onnx` - Exported depth model.
*   `depth_anything_v2_small.onnx.data` - Model weights.

---

## 2. On-Board Installation (Debian ARM64)

SSH into your Arduino UNO Q board and follow these steps:

### Step 1: Install System Libraries
Ensure the necessary system tools and OpenCV libraries are installed:
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv python3-opencv ffmpeg libgomp1
```

### Step 2: Create a Virtual Environment
Initialize a clean environment on the board:
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Python Dependencies
```bash
pip install --upgrade pip
pip install numpy opencv-python onnxruntime transformers
```
*(Note: We do not need `torch` or `torchvision` on the board because the inference runs entirely using lightweight ONNX Runtime sessions).*

---

## 3. Qualcomm QNN NPU/DSP Acceleration Setup

The QRB2210 features a Qualcomm Hexagon NPU/DSP. To leverage this hardware acceleration instead of running on the CPU:

1.  **Obtain QNN EP Libraries**: Ensure the Qualcomm AI Engine Direct (QAIRT SDK) or the QNN Execution Provider libraries (`libQnnHtp.so` / `libQnnCpu.so` / `libQnnGpu.so`) are installed on the board. On official Arduino Debian images, these are typically located under:
    *   `/usr/lib/libQnnHtp.so` or `/opt/qcom/qnn/...`
2.  **Verify QNN Support**:
    Check if the QNN Execution Provider is listed in ONNX Runtime:
    ```bash
    python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
    ```
3.  **Run with QNN EP**:
    Run the application and pass the absolute path of the Hexagon backend:
    ```bash
    python3 main.py --source 0 --qnn-backend-path /usr/lib/libQnnHtp.so
    ```

If the QNN Execution Provider is not found, the script will print a warning and automatically fall back to CPU execution without crashing.

---

## 4. Run commands

### Live Stream from Loki Webcam:
```bash
python3 main.py --source 0
```

### Process Video Footage (Dashcam Video):
```bash
python3 process_video.py
```

### Tune Calibration in Real-Time:
Focus on the video window and use:
*   `w` / `s` to adjust scaling multiplier.
*   `a` / `d` to adjust shift offset (in meters).
*   `c` to save settings to `calibration.json`.
*   `q` to quit cleanly.
