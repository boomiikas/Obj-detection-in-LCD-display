import os
import sys
import time
import argparse
import threading
import cv2
import numpy as np
import onnxruntime as ort

from utils import logger, CalibrationState, FrameBuffer, WebDashboardConnector
from detector import ONNXObjectDetector
from depth_estimator import ONNXDepthEstimator
from renderer import Renderer

class VisionPipeline:
    """Manages the real-time multithreaded object detection and distance estimation pipeline."""
    def __init__(self, args):
        self.args = args
        self.running = False
        
        # Initialize calibration state
        self.calibration = CalibrationState()
        self.calibration.load_from_json(args.calibration_file)
        
        # Thread-safe buffers
        self.input_buffer = FrameBuffer()
        self.output_buffer = FrameBuffer()
        self.dashboard_connector = WebDashboardConnector()
        
        # Configure execution providers dynamically
        self.providers = self._configure_providers()
        
        # Load detectors and estimators (initialized inside the thread to avoid GIL/thread context issues on some backends)
        self.detector = None
        self.depth_estimator = None
        self.renderer = Renderer(font_scale=args.font_scale)
        
        # Performance tracking metrics
        self.perf_metrics = {
            "fps": 0.0,
            "yolo_time": 0.0,
            "depth_time": 0.0
        }
        self.perf_lock = threading.Lock()
        
        # Thread handles
        self.capture_thread = None
        self.processing_thread = None
        
    def _configure_providers(self):
        """Discovers and configures ORT execution providers based on system capabilities and user options."""
        available = ort.get_available_providers()
        logger.info(f"Available ONNX Runtime Execution Providers: {available}")
        
        providers = []
        
        # Check for QNN EP if backend path is supplied
        if self.args.qnn_backend_path:
            if "QNNExecutionProvider" in available:
                logger.info(f"Configuring QNNExecutionProvider with backend: {self.args.qnn_backend_path}")
                providers.append(("QNNExecutionProvider", {
                    "backend_path": self.args.qnn_backend_path
                }))
            else:
                logger.warning("QNNExecutionProvider was requested, but it is not available in the current ONNX Runtime installation. QNN EP skipped.")
        elif "QNNExecutionProvider" in available:
            logger.info("QNNExecutionProvider is available on this system, but '--qnn-backend-path' was not provided. QNN EP skipped.")
            
        # Check for CUDA GPU acceleration
        if "CUDAExecutionProvider" in available:
            logger.info("Enabling CUDAExecutionProvider for GPU acceleration.")
            providers.append("CUDAExecutionProvider")
            
        # Default CPU fallback
        providers.append("CPUExecutionProvider")
        logger.info(f"Final ordered Execution Providers priority list: {providers}")
        return providers
        
    def start(self):
        """Starts the capture and processing threads."""
        self.running = True
        
        # Spawn threads
        self.capture_thread = threading.Thread(
            target=self._capture_loop, 
            name="CameraCapture", 
            daemon=True
        )
        self.processing_thread = threading.Thread(
            target=self._processing_loop, 
            name="InferenceProcessor", 
            daemon=True
        )
        
        self.capture_thread.start()
        self.processing_thread.start()
        logger.info("Vision pipeline threads started successfully.")
        
    def stop(self):
        """Stops the threads and releases resources."""
        logger.info("Stopping vision pipeline...")
        self.running = False
        
        if self.capture_thread:
            self.capture_thread.join(timeout=2.0)
        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)
        logger.info("Pipeline stopped.")

    def _capture_loop(self):
        """Camera Capture Thread: Continuously grabs frames from camera, ensuring no stale buffers."""
        source = self.args.source
        # Try parsing integer camera index
        try:
            source = int(source)
        except ValueError:
            pass
            
        cap = None
        while self.running:
            if cap is None or not cap.isOpened():
                logger.info(f"Opening camera source: {source}...")
                cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    logger.error(f"Failed to open video source: {source}. Retrying in 2 seconds...")
                    time.sleep(2.0)
                    continue
                # Optional camera configuration adjustments for resolution (e.g. 640x480 for lower latency)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                
            ret, frame = cap.read()
            if not ret:
                logger.warning("Camera read failed (disconnection?). Re-initializing camera...")
                cap.release()
                cap = None
                time.sleep(1.0)
                continue
                
            # Push frame to buffer (drops previous frame if it hasn't been read, keeping pipeline fresh)
            self.input_buffer.set(frame)
            
        if cap is not None:
            cap.release()
            logger.info("Camera capture hardware released.")
            
    def _processing_loop(self):
        """Inference Processor Thread: Runs YOLOv8 object detection, depth estimation, and annotates frames."""
        # Initialize inference engines inside thread context
        try:
            self.detector = ONNXObjectDetector(
                model_path=self.args.onnx_detector,
                conf_threshold=self.args.conf,
                providers=self.providers
            )
            self.depth_estimator = ONNXDepthEstimator(
                model_path=self.args.onnx_depth,
                providers=self.providers
            )
        except Exception as e:
            logger.critical(f"Failed to initialize models in processing thread: {e}")
            self.running = False
            return
            
        frame_count = 0
        last_time = time.time()
        fps_smoothing = 0.9
        
        # Temporal caching of depth map for frame skipping
        cached_depth_map = None
        
        logger.info("Entering inference processing loop.")
        while self.running:
            # Wait for a fresh frame from the capture thread
            if not self.input_buffer.wait_for_new_frame(timeout=0.1):
                continue
                
            frame = self.input_buffer.get()
            if frame is None:
                continue
                
            t_start = time.time()
            
            # 1. Run YOLOv8 Object Detection
            t0 = time.time()
            boxes = self.detector.detect(frame)
            t_yolo = time.time() - t0
            
            # 2. Run Monocular Depth Estimation with Frame Skipping
            t0 = time.time()
            t_depth = 0.0
            
            # Determine if we should perform depth inference or reuse cache
            should_run_depth = (frame_count % self.args.depth_skip_frames == 0) or (cached_depth_map is None)
            
            if should_run_depth:
                cached_depth_map = self.depth_estimator.estimate_depth(frame)
                t_depth = time.time() - t0
            else:
                # Reusing depth map. Depth estimation time is essentially 0 ms
                t_depth = 0.0
                
            # 3. Compute Distance for Each Box independently
            distances = []
            for box in boxes:
                dist = self.depth_estimator.get_distance_at_box(
                    cached_depth_map, 
                    box, 
                    self.calibration
                )
                distances.append(dist)
                
            # 4. Render Annotations and Performance HUD
            t_total = time.time() - t_start
            
            # Calculate rolling average FPS
            current_fps = 1.0 / t_total if t_total > 0 else 0.0
            with self.perf_lock:
                self.perf_metrics["fps"] = (self.perf_metrics["fps"] * fps_smoothing) + (current_fps * (1.0 - fps_smoothing))
                if should_run_depth:
                    # Update latency metrics on run frame
                    self.perf_metrics["yolo_time"] = (self.perf_metrics["yolo_time"] * 0.8) + (t_yolo * 0.2)
                    self.perf_metrics["depth_time"] = (self.perf_metrics["depth_time"] * 0.8) + (t_depth * 0.2)
                else:
                    self.perf_metrics["yolo_time"] = (self.perf_metrics["yolo_time"] * 0.8) + (t_yolo * 0.2)
                    
            annotated_frame = self.renderer.draw(
                frame, 
                boxes, 
                distances, 
                self.perf_metrics, 
                self.calibration
            )
            
            # 5. Push Output Frame to rendering GUI thread
            self.output_buffer.set(annotated_frame)
            
            # 6. Push to Dashboard hooks
            # Compress to JPEG asynchronously for future dashboard use
            try:
                ret, jpeg = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    metadata = {
                        "timestamp": time.time(),
                        "fps": float(self.perf_metrics["fps"]),
                        "detections_count": len(boxes),
                        "detections": [{"box": box, "distance_m": dist} for box, dist in zip(boxes, distances)]
                    }
                    self.dashboard_connector.push_data(jpeg.tobytes(), metadata)
            except Exception as e:
                logger.error(f"Dashboard encoder error: {e}")
                
            frame_count += 1

def main():
    parser = argparse.ArgumentParser(description="Real-Time Object Detection & Distance Estimation on Arduino UNO Q")
    
    # Execution Arguments
    parser.add_argument("--source", type=str, default="0", help="Camera index (e.g. 0) or path to video file")
    parser.add_argument("--onnx-detector", type=str, default="yolov8n.onnx", help="Path to YOLOv8n ONNX model")
    parser.add_argument("--onnx-depth", type=str, default="depth_anything_v2_small.onnx", help="Path to Depth Anything V2 / MiDaS ONNX model")
    parser.add_argument("--calibration-file", type=str, default="calibration.json", help="Path to JSON file containing calibration values")
    
    # Optimization Arguments
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO object detection confidence threshold")
    parser.add_argument("--depth-skip-frames", type=int, default=1, help="Temporal frame-skipping factor for depth estimation (1 = every frame)")
    parser.add_argument("--qnn-backend-path", type=str, default="", help="Path to QNN backend library (e.g., /usr/lib/libQnnHtp.so)")
    
    # UI Arguments
    parser.add_argument("--font-scale", type=float, default=0.5, help="HUD text font scale multiplier")
    parser.add_argument("--export-onnx", action="store_true", help="Download and export models to ONNX directly")
    
    args = parser.parse_args()
    
    if args.export_onnx:
        # Prompt model exporter directly
        logger.info("Exporting models to ONNX format...")
        from export_models import export_yolo, export_depth_estimator
        export_yolo(args.onnx_detector)
        # Check if depth model is midas
        depth_repo = "depth-anything/Depth-Anything-V2-Small-hf"
        input_size = 518
        if "midas" in args.onnx_depth.lower():
            depth_repo = "intel/midas-small"
            input_size = 256
        export_depth_estimator(depth_repo, args.onnx_depth, input_size)
        sys.exit(0)
        
    # Start pipeline
    pipeline = VisionPipeline(args)
    pipeline.start()
    
    window_name = "Arduino UNO Q Edge AI Demo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    # 7-inch Display adjustments (Set resolution bounds)
    cv2.resizeWindow(window_name, 1024, 600)
    
    logger.info("Entering main GUI loop on the main thread.")
    try:
        while pipeline.running:
            # Retrieve processed annotated frame
            frame = pipeline.output_buffer.get()
            
            if frame is not None:
                cv2.imshow(window_name, frame)
                
            # Process Keyboard Controls (waitKey is critical for drawing frames in OpenCV)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('w'):
                # Increase calibration scale factor (multiplier)
                pipeline.calibration.adjust_scale(0.5)
                scale, _ = pipeline.calibration.get_params()
                logger.info(f"Calibration Scale increased to: {scale:.3f}")
            elif key == ord('s'):
                # Decrease calibration scale factor (multiplier)
                pipeline.calibration.adjust_scale(-0.5)
                scale, _ = pipeline.calibration.get_params()
                logger.info(f"Calibration Scale decreased to: {scale:.3f}")
            elif key == ord('a'):
                # Increase calibration shift offset (moves distance closer)
                pipeline.calibration.adjust_shift(-0.1)
                _, shift = pipeline.calibration.get_params()
                logger.info(f"Calibration Shift decreased to: {shift:.3f}")
            elif key == ord('d'):
                # Decrease calibration shift offset (moves distance further)
                pipeline.calibration.adjust_shift(0.1)
                _, shift = pipeline.calibration.get_params()
                logger.info(f"Calibration Shift increased to: {shift:.3f}")
            elif key == ord('c'):
                # Save calibration values to JSON
                pipeline.calibration.save_to_json(args.calibration_file)
                
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received.")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        logger.info("Application exited cleanly.")

if __name__ == "__main__":
    main()
