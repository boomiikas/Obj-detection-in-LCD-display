import os
import urllib.request
import cv2
import time
from detector import ONNXObjectDetector
from depth_estimator import ONNXDepthEstimator
from renderer import Renderer
from utils import logger, CalibrationState

def download_sample_image(url, save_path):
    """Downloads a sample image from the internet if it doesn't exist locally."""
    if not os.path.exists(save_path):
        logger.info(f"Downloading sample verification image from {url}...")
        try:
            urllib.request.urlretrieve(url, save_path)
            logger.info(f"Sample image saved to: {save_path}")
        except Exception as e:
            logger.error(f"Failed to download sample image: {e}")
            raise e
    else:
        logger.info(f"Using existing sample image: {save_path}")

def run_test():
    sample_url = "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg"
    image_path = "sample.jpg"
    output_path = "output_test.jpg"
    
    # Check if models exist
    detector_model = "yolov8n.onnx"
    depth_model = "depth_anything_v2_small.onnx"
    
    if not os.path.exists(detector_model) or not os.path.exists(depth_model):
        logger.error("ONNX models are missing in the current folder. Please export them first by running:")
        logger.error("python main.py --export-onnx")
        return
        
    try:
        download_sample_image(sample_url, image_path)
    except Exception:
        logger.error("Failed to acquire sample image. Please place a 'sample.jpg' manually in the folder and run again.")
        return
        
    logger.info("Initializing models on CPU...")
    # Initialize sessions on CPU for laptop verification
    detector = ONNXObjectDetector(model_path=detector_model, conf_threshold=0.25, providers=["CPUExecutionProvider"])
    depth_estimator = ONNXDepthEstimator(model_path=depth_model, providers=["CPUExecutionProvider"])
    
    # Load calibration parameters (defaults or from calibration.json)
    calibration = CalibrationState()
    calibration.load_from_json("calibration.json")
    
    logger.info(f"Reading image: {image_path}")
    frame = cv2.imread(image_path)
    if frame is None:
        logger.error("Could not read image file.")
        return
        
    logger.info("Running object detection...")
    t_start = time.time()
    boxes = detector.detect(frame)
    t_yolo = time.time() - t_start
    logger.info(f"Detected {len(boxes)} objects in {t_yolo*1000:.1f} ms.")
    
    logger.info("Running depth estimation...")
    t_start = time.time()
    depth_map = depth_estimator.estimate_depth(frame)
    t_depth = time.time() - t_start
    logger.info(f"Generated depth map in {t_depth*1000:.1f} ms.")
    
    # Calculate distances
    distances = []
    for idx, box in enumerate(boxes):
        dist = depth_estimator.get_distance_at_box(depth_map, box, calibration)
        distances.append(dist)
        logger.info(f"  Object {idx+1}: Box={box}, Center depth sample, Computed Distance={dist:.2f} m")
        
    # Draw annotations
    renderer = Renderer()
    perf_metrics = {
        "fps": 1.0 / (t_yolo + t_depth),
        "yolo_time": t_yolo,
        "depth_time": t_depth
    }
    
    logger.info("Annotating and rendering output...")
    annotated_frame = renderer.draw(frame, boxes, distances, perf_metrics, calibration)
    
    # Save the output image
    cv2.imwrite(output_path, annotated_frame)
    logger.info(f"Verification output saved to: {output_path}")
    logger.info("You can open this image file to visually verify that bounding boxes and distance values are drawn correctly.")

if __name__ == "__main__":
    run_test()
