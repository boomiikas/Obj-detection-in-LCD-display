import os
import cv2
import time
from tqdm import tqdm
from detector import ONNXObjectDetector
from depth_estimator import ONNXDepthEstimator
from renderer import Renderer
from utils import logger, CalibrationState

def process_video_file(input_path, output_path):
    # Check if models exist
    detector_model = "yolov8n.onnx"
    depth_model = "depth_anything_v2_small.onnx"
    
    if not os.path.exists(detector_model) or not os.path.exists(depth_model):
        logger.error("ONNX models are missing. Please run model export first.")
        return
        
    logger.info("Initializing models on CPU...")
    detector = ONNXObjectDetector(model_path=detector_model, conf_threshold=0.25, providers=["CPUExecutionProvider"])
    depth_estimator = ONNXDepthEstimator(model_path=depth_model, providers=["CPUExecutionProvider"])
    
    # Load calibration parameters (defaults or from calibration.json)
    calibration = CalibrationState()
    calibration.load_from_json("calibration.json")
    
    logger.info(f"Opening video: {input_path}")
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        logger.error(f"Could not open input video: {input_path}")
        return
        
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps <= 0:
        fps = 30.0
        
    logger.info(f"Video Properties: Resolution={width}x{height}, FPS={fps}, Total Frames={total_frames}")
    
    # Set up VideoWriter (using standard mp4v codec for mp4 format)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    renderer = Renderer(font_scale=0.5)
    
    # Track statistics
    sum_yolo_time = 0.0
    sum_depth_time = 0.0
    frame_count = 0
    
    logger.info("Processing video frames...")
    
    # We will use simple printing if tqdm logging is too verbose in logs
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        t0 = time.time()
        # 1. Detect objects
        ty_start = time.time()
        boxes = detector.detect(frame)
        t_yolo = time.time() - ty_start
        sum_yolo_time += t_yolo
        
        # 2. Estimate depth
        td_start = time.time()
        depth_map = depth_estimator.estimate_depth(frame)
        t_depth = time.time() - td_start
        sum_depth_time += t_depth
        
        # 3. Calculate distance for each box
        distances = []
        for box in boxes:
            dist = depth_estimator.get_distance_at_box(depth_map, box, calibration)
            distances.append(dist)
            
        t_frame = time.time() - t0
        
        # 4. Render annotations
        perf_metrics = {
            "fps": 1.0 / t_frame if t_frame > 0 else 0.0,
            "yolo_time": t_yolo,
            "depth_time": t_depth
        }
        
        annotated_frame = renderer.draw(frame, boxes, distances, perf_metrics, calibration)
        
        # Write to output video file
        out.write(annotated_frame)
        
        frame_count += 1
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            logger.info(f"Processed {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%) - Elapsed: {elapsed:.1f}s")
            
    cap.release()
    out.release()
    
    total_time = time.time() - start_time
    logger.info("Video processing complete!")
    logger.info(f"Saved processed output to: {output_path}")
    logger.info(f"Total time taken: {total_time:.1f} seconds ({frame_count / total_time:.1f} average FPS)")
    logger.info(f"Average YOLO detection latency: {sum_yolo_time / frame_count * 1000:.1f} ms")
    logger.info(f"Average Depth estimation latency: {sum_depth_time / frame_count * 1000:.1f} ms")

if __name__ == "__main__":
    input_file = "Screen Recording 2026-07-09 160515.mp4"
    output_file = "output_processed.mp4"
    
    if not os.path.exists(input_file):
        # Look for any .mp4 file in current directory
        mp4_files = [f for f in os.listdir('.') if f.endswith('.mp4') and f != "output_processed.mp4"]
        if mp4_files:
            input_file = mp4_files[0]
            logger.info(f"Selected video file: {input_file}")
        else:
            logger.error("No input MP4 files found in the folder.")
            exit(1)
            
    process_video_file(input_file, output_file)
