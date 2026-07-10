import os
import cv2
import numpy as np
import onnxruntime as ort
from utils import logger

class ONNXDepthEstimator:
    """Monocular depth estimator running on ONNX Runtime."""
    def __init__(self, model_path="depth_anything_v2_small.onnx", providers=None):
        self.model_path = model_path
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Depth estimation ONNX model file not found at: {model_path}. "
                                    f"Please run 'python export_models.py' first to generate it.")
                                    
        # Default providers if not specified
        if providers is None:
            providers = ort.get_available_providers()
            logger.info(f"Depth Estimator using default available providers: {providers}")
            
        logger.info(f"Loading depth estimator from {model_path}...")
        try:
            self.session = ort.InferenceSession(model_path, providers=providers)
        except Exception as e:
            logger.error(f"Failed to load depth model {model_path} with providers {providers}: {e}")
            logger.info("Retrying with CPUExecutionProvider...")
            self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape  # e.g., [1, 3, 518, 518] or [1, 3, 256, 256]
        
        # Parse dimensions safely (ONNX files with dynamic axes may return string placeholders)
        h_dim = self.input_shape[2]
        w_dim = self.input_shape[3]
        
        self.input_height = h_dim if isinstance(h_dim, int) else (256 if "midas" in model_path.lower() else 518)
        self.input_width = w_dim if isinstance(w_dim, int) else (256 if "midas" in model_path.lower() else 518)
        
        logger.info(f"Depth Estimator resolved input size: {self.input_width}x{self.input_height}")
        
    def estimate_depth(self, frame):
        """Generates a raw relative depth map for the input frame.
        Returns:
            np.ndarray: Depth map resized to match input frame dimensions.
        """
        orig_h, orig_w = frame.shape[:2]
        
        # 1. Preprocess: Resize, convert BGR -> RGB, and normalize with ImageNet stats
        resized = cv2.resize(frame, (self.input_width, self.input_height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (rgb - mean) / std
        
        # HWC to BCHW
        input_data = np.transpose(normalized, (2, 0, 1))
        input_data = np.expand_dims(input_data, axis=0)
        
        # 2. Run ONNX session
        try:
            outputs = self.session.run(None, {self.input_name: input_data})
            raw_depth = outputs[0][0]  # shape: [H_in, W_in]
        except Exception as e:
            logger.error(f"Inference error during depth estimation: {e}")
            return np.zeros((orig_h, orig_w), dtype=np.float32)
            
        # 3. Post-process: Resize depth map back to original frame shape using cubic interpolation
        depth_map = cv2.resize(raw_depth, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        
        return depth_map
        
    def get_distance_at_box(self, depth_map, box, calibration_state, patch_size=5):
        """Samples relative depth at the center of the bounding box and maps it to meters.
        Args:
            depth_map (np.ndarray): Depth map with dimensions matching the original frame.
            box (list): Bounding box coordinates [x1, y1, x2, y2].
            calibration_state (CalibrationState): Active calibration settings.
            patch_size (int): Dimensions of the box patch around the center to calculate median depth.
        Returns:
            float: Estimated distance in meters.
        """
        x1, y1, x2, y2 = box
        h, w = depth_map.shape
        
        # Compute bounding box center
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        
        # Sample patch around center for robust median extraction (avoids noise/outliers)
        half_p = patch_size // 2
        ymin = max(0, cy - half_p)
        ymax = min(h, cy + half_p + 1)
        xmin = max(0, cx - half_p)
        xmax = min(w, cx + half_p + 1)
        
        patch = depth_map[ymin:ymax, xmin:xmax]
        if patch.size == 0:
            # Fallback to single point clamping if patch is out of bounds
            cx_clamped = np.clip(cx, 0, w - 1)
            cy_clamped = np.clip(cy, 0, h - 1)
            raw_depth_val = float(depth_map[cy_clamped, cx_clamped])
        else:
            raw_depth_val = float(np.median(patch))
            
        # Get latest scale and shift parameters
        scale, shift = calibration_state.get_params()
        
        # Relative depth (disparity) to physical distance (meters) formula:
        # distance = scale / (raw_depth_val + epsilon) + shift
        # We enforce a physical lower bound of 0.1m and upper bound of 100m.
        distance = scale / (raw_depth_val + 1e-6) + shift
        distance = np.clip(distance, 0.1, 100.0)
        
        return float(distance)
