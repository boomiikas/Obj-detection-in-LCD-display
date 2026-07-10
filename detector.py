import os
import cv2
import numpy as np
import onnxruntime as ort
from utils import logger

class ONNXObjectDetector:
    """YOLOv8n object detector running on ONNX Runtime."""
    def __init__(self, model_path="yolov8n.onnx", conf_threshold=0.25, nms_threshold=0.45, providers=None):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLOv8n ONNX model file not found at: {model_path}. "
                                    f"Please run 'python export_models.py' first to generate it.")
                                    
        # Default providers if not specified
        if providers is None:
            providers = ort.get_available_providers()
            logger.info(f"YOLOv8 Detector using default available providers: {providers}")
            
        logger.info(f"Loading YOLOv8n detector from {model_path}...")
        try:
            self.session = ort.InferenceSession(model_path, providers=providers)
        except Exception as e:
            logger.error(f"Failed to load ONNX model {model_path} with providers {providers}: {e}")
            logger.info("Retrying with CPUExecutionProvider...")
            self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape  # Expects [1, 3, 640, 640]
        
        # Parse dimensions safely
        h_dim = self.input_shape[2]
        w_dim = self.input_shape[3]
        self.input_height = h_dim if isinstance(h_dim, int) else 640
        self.input_width = w_dim if isinstance(w_dim, int) else 640
        
        logger.info(f"YOLO Detector resolved input size: {self.input_width}x{self.input_height}")
        
    def detect(self, frame):
        """Runs YOLOv8n object detection on a single frame.
        Returns:
            list: Bounding boxes as list of [x1, y1, x2, y2]
        """
        orig_h, orig_w = frame.shape[:2]
        
        # 1. Preprocess: Resize and scale to [0.0, 1.0]
        resized = cv2.resize(frame, (self.input_width, self.input_height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        input_data = rgb.astype(np.float32) / 255.0
        
        # HWC to BCHW
        input_data = np.transpose(input_data, (2, 0, 1))
        input_data = np.expand_dims(input_data, axis=0)
        
        # 2. Run ONNX session
        try:
            outputs = self.session.run(None, {self.input_name: input_data})
            output = outputs[0][0]  # shape: [84, 8400]
        except Exception as e:
            logger.error(f"Inference error during object detection: {e}")
            return []
            
        # 3. Post-process: Parse outputs
        # output is [84, 8400]. Rows: 0-3 are box coords (xc, yc, w, h), 4-83 are class confidences.
        output = output.T  # Shape: [8400, 84]
        
        boxes = []
        confidences = []
        
        scale_x = orig_w / float(self.input_width)
        scale_y = orig_h / float(self.input_height)
        
        for row in output:
            class_scores = row[4:]
            class_id = np.argmax(class_scores)
            confidence = class_scores[class_id]
            
            if confidence >= self.conf_threshold:
                xc, yc, w, h = row[0:4]
                # Convert center coordinates to top-left corner
                x1 = xc - w / 2.0
                y1 = yc - h / 2.0
                
                # OpenCV NMSBoxes expects integer boxes formatted as [x, y, width, height]
                boxes.append([int(x1), int(y1), int(w), int(h)])
                confidences.append(float(confidence))
                
        if not boxes:
            return []
            
        # 4. Non-Maximum Suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)
        
        final_boxes = []
        if len(indices) > 0:
            # Handle flattened indices array safely (OpenVINO / OpenCV format compatibility)
            flat_indices = np.array(indices).flatten()
            for idx in flat_indices:
                x, y, w, h = boxes[idx]
                
                # Scale back to original frame size
                x1_orig = int(x * scale_x)
                y1_orig = int(y * scale_y)
                x2_orig = int((x + w) * scale_x)
                y2_orig = int((y + h) * scale_y)
                
                # Clip coordinates to image boundaries
                x1 = max(0, x1_orig)
                y1 = max(0, y1_orig)
                x2 = min(orig_w, x2_orig)
                y2 = min(orig_h, y2_orig)
                
                final_boxes.append([x1, y1, x2, y2])
                
        return final_boxes
