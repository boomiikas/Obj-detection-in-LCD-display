import cv2
import numpy as np

class Renderer:
    """Renders elegant annotations, bounding boxes, distance estimates, and performance HUD on the video stream."""
    def __init__(self, theme_color=(0, 255, 127), text_color=(255, 255, 255), hud_bg_alpha=0.6, font_scale=0.5):
        # Default theme color: Spring Green (0, 255, 127) for high visibility and premium look
        self.theme_color = theme_color
        self.text_color = text_color
        self.hud_bg_alpha = hud_bg_alpha
        self.font = cv2.FONT_HERSHEY_DUPLEX
        self.font_scale = font_scale
        self.thickness = 2
        
    def draw(self, frame, boxes, distances, performance_metrics, calibration_state):
        """Draws annotations on the given frame.
        Args:
            frame (np.ndarray): OpenCV image frame.
            boxes (list): List of detected bounding boxes [[x1, y1, x2, y2], ...]
            distances (list): List of estimated distances corresponding to boxes.
            performance_metrics (dict): Dict containing 'fps', 'yolo_time', 'depth_time'
            calibration_state (CalibrationState): Current calibration parameters.
        Returns:
            np.ndarray: Annotated image frame.
        """
        # Create a copy to prevent in-place modification warnings if frame is read-only
        annotated_frame = frame.copy()
        
        # 1. Draw Bounding Boxes and Distance Labels
        for box, dist in zip(boxes, distances):
            x1, y1, x2, y2 = box
            
            # Draw standard bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), self.theme_color, 1)
            
            # Draw modern, thick corner ticks for aesthetic enhancement
            tick_len = min(15, (x2 - x1) // 4, (y2 - y1) // 4)
            corner_thickness = self.thickness + 2
            
            # Top-left corner
            cv2.line(annotated_frame, (x1, y1), (x1 + tick_len, y1), self.theme_color, corner_thickness)
            cv2.line(annotated_frame, (x1, y1), (x1, y1 + tick_len), self.theme_color, corner_thickness)
            
            # Top-right corner
            cv2.line(annotated_frame, (x2, y1), (x2 - tick_len, y1), self.theme_color, corner_thickness)
            cv2.line(annotated_frame, (x2, y1), (x2, y1 + tick_len), self.theme_color, corner_thickness)
            
            # Bottom-left corner
            cv2.line(annotated_frame, (x1, y2), (x1 + tick_len, y2), self.theme_color, corner_thickness)
            cv2.line(annotated_frame, (x1, y2), (x1, y2 - tick_len), self.theme_color, corner_thickness)
            
            # Bottom-right corner
            cv2.line(annotated_frame, (x2, y2), (x2 - tick_len, y2), self.theme_color, corner_thickness)
            cv2.line(annotated_frame, (x2, y2), (x2, y2 - tick_len), self.theme_color, corner_thickness)
            
            # Draw center sampling dot
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.circle(annotated_frame, (cx, cy), 4, (0, 0, 255), -1) # Red sampling dot
            
            # Draw distance label centered above the bounding box
            label = f"{dist:.2f} m"
            (text_w, text_h), baseline = cv2.getTextSize(label, self.font, self.font_scale, 1)
            
            # Compute label position
            tx = cx - text_w // 2
            ty = y1 - 10
            
            # Bounds checking for label
            if ty - text_h < 0:
                ty = y2 + text_h + 10
                
            # Render background banner for label
            padding = 4
            bx1 = max(0, tx - padding)
            by1 = max(0, ty - text_h - padding)
            bx2 = min(annotated_frame.shape[1], tx + text_w + padding)
            by2 = min(annotated_frame.shape[0], ty + baseline + padding)
            
            sub_img = annotated_frame[by1:by2, bx1:bx2]
            rect = np.zeros_like(sub_img)
            # Alpha blend text background (60% transparency)
            cv2.addWeighted(sub_img, 1.0 - self.hud_bg_alpha, rect, self.hud_bg_alpha, 0, sub_img)
            
            # Put text
            cv2.putText(annotated_frame, label, (tx, ty), self.font, self.font_scale, self.text_color, 1, cv2.LINE_AA)
            
        # 2. Draw Performance HUD Overlay (Top-Left)
        scale, shift = calibration_state.get_params()
        fps = performance_metrics.get("fps", 0.0)
        yolo_time = performance_metrics.get("yolo_time", 0.0)
        depth_time = performance_metrics.get("depth_time", 0.0)
        
        hud_lines = [
            f"FPS: {fps:.1f}",
            f"YOLO Latency: {yolo_time * 1000:.1f} ms",
            f"Depth Latency: {depth_time * 1000:.1f} ms",
            f"Calibration Scale (w/s): {scale:.3f}",
            f"Calibration Shift (a/d): {shift:.3f} m",
            "[c] Save Calibration | [q] Exit"
        ]
        
        # Calculate HUD panel dimensions
        line_height = 20
        padding = 10
        panel_w = 280
        panel_h = (len(hud_lines) * line_height) + (padding * 2)
        
        # Draw HUD background
        if panel_h < annotated_frame.shape[0] and panel_w < annotated_frame.shape[1]:
            sub_hud = annotated_frame[0:panel_h, 0:panel_w]
            hud_bg = np.zeros_like(sub_hud)
            cv2.addWeighted(sub_hud, 1.0 - self.hud_bg_alpha, hud_bg, self.hud_bg_alpha, 0, sub_hud)
            
            # Print HUD text
            for idx, line in enumerate(hud_lines):
                # Green accents for performance values, white for labels
                color = self.text_color
                if "FPS" in line or "Latency" in line:
                    color = self.theme_color
                elif "Calibration" in line:
                    color = (255, 200, 50) # Orange-Yellow
                    
                ty = padding + (idx + 1) * line_height - 5
                cv2.putText(annotated_frame, line, (padding, ty), self.font, self.font_scale, color, 1, cv2.LINE_AA)
                
        return annotated_frame
