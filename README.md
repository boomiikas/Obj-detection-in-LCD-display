# Real-Time Object Detection & Distance Estimation (Laptop & Arduino UNO Q)

This repository contains a modular, real-time edge AI application that runs object detection and monocular depth estimation on live webcam streams or video files. It is optimized for low latency and is designed to run on both a developer's laptop (Phase 1) and the **Arduino UNO Q** powered by the **Qualcomm QRB2210 MPU** running Debian Linux (Phase 2).

---

## Key Features
*   **Modular Architecture**: Clean separation between capture, detection, depth estimation, rendering, and pipeline utilities.
*   **ONNX Runtime Inference**: High-performance, lightweight execution of YOLOv8n and Depth Anything V2 Small on CPU/NPU without requiring a heavy PyTorch dependency at runtime.
*   **Live Distance Calibration**: Interactive keyboard-based calibration controls to tune depth estimation scaling on-the-fly.
*   **Multi-Threaded Execution**: Separate camera acquisition and processing threads to eliminate frame buffering latency.
*   **Dashboard Hooks**: Integrates thread-safe queues designed to stream processed JPEG frames and JSON metadata to a future web dashboard.

---

## Directory Structure

*   `main.py` — Application entry point; manages the multithreaded capture/processing pipeline, OpenCV window rendering, and keyboard calibration event loop.
*   `detector.py` — Houses `ONNXObjectDetector`, loading `yolov8n.onnx` and performing object detection and Non-Maximum Suppression (NMS).
*   `depth_estimator.py` — Houses `ONNXDepthEstimator`, loading `depth_anything_v2_small.onnx` to generate depth maps and convert center coordinates to physical meters.
*   `renderer.py` — Houses `Renderer`, drawing custom bounding boxes with corner tick highlights, distance labels, and a performance statistics HUD.
*   `utils.py` — Provides shared helpers: thread-safe `FrameBuffer`, `CalibrationState` persistence, and the `WebDashboardConnector`.
*   `requirements.txt` — Lists required python packages.
*   `calibration.json` — Saves calibration settings (`scale` and `shift` params).
*   `export_models.py` — Helper script to download PyTorch models and export them to ONNX files.
*   `test_on_image.py` — Verification script that downloads a test image, runs the models, and outputs `output_test.jpg`.
*   `process_video.py` — Verification script to process video footage frame-by-frame and output `output_processed.mp4`.
*   `DEBIAN_DEPLOYMENT.md` — Teammate deployment guide specifically for the Arduino UNO Q.

---

## 1. Laptop Development Setup (Phase 1)

Follow these steps to set up and test the pipeline on your Windows/Linux developer laptop:

### Installation
1.  **Clone / Copy the directory** and navigate into it.
2.  **Create and activate a virtual environment**:
    ```bash
    python -m venv venv
    # Windows:
    .\venv\Scripts\activate
    # Linux/macOS:
    source venv/bin/activate
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

### Export the ONNX Models
Generate the ONNX models by running:
```bash
python main.py --export-onnx
```
This will download the pretrained PyTorch weights and convert them to `yolov8n.onnx` and `depth_anything_v2_small.onnx`.

### Verification Runs
1.  **Verify using a test image**:
    ```bash
    python test_on_image.py
    ```
    This outputs `output_test.jpg` showing visual annotations and computed distance measurements.
2.  **Verify using a video file**:
    Place a video in the folder and run:
    ```bash
    python process_video.py
    ```
    This outputs `output_processed.mp4` with full overlay annotations.
3.  **Run Live Web Camera stream**:
    ```bash
    python main.py --source 0
    ```

---

## 2. Dynamic Distance Calibration

To ensure the distance estimates in meters are accurate for your camera setup, perform a one-time calibration:

1.  Place an object exactly **2.0 meters** in front of the camera.
2.  Run the live app: `python main.py --source 0`.
3.  Focus on the video display window and use your keyboard:
    *   `w` / `s` — Increase / decrease the **Scale** multiplier.
    *   `a` / `d` — Decrease / increase the **Shift** offset (moves distance closer or further).
4.  Adjust the settings until the bounding box distance label reads exactly `2.00 m`.
5.  Press **`c`** to save your calibration parameters to `calibration.json`. The system is now calibrated.
6.  Press **`q`** to quit.

---

## 3. Arduino UNO Q Deployment (Phase 2)

When ready to hand over the project to your teammate for deployment on the Arduino UNO Q board:

1.  Zip the folder **excluding** `venv` and `__pycache__` folders (or use the pre-packaged `arduino_uno_q_deployment.zip`).
2.  Copy it to the Arduino's local filesystem.
3.  Refer to **`DEBIAN_DEPLOYMENT.md`** for detailed board instructions on setting up packages and configuring the Qualcomm QNN EP hardware acceleration.
