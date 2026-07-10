import os
import json
import logging
import threading
import queue
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(threadName)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("ArduinoUnoQ-Vision")

class CalibrationState:
    """Manages distance calibration parameters and saves/loads them to/from a JSON file."""
    def __init__(self, scale=10.0, shift=0.0):
        self.scale = scale
        self.shift = shift
        self.lock = threading.Lock()
        
    def load_from_json(self, file_path="calibration.json"):
        with self.lock:
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                        self.scale = data.get("scale", self.scale)
                        self.shift = data.get("shift", self.shift)
                    logger.info(f"Loaded calibration from {file_path}: scale={self.scale:.4f}, shift={self.shift:.4f}")
                except Exception as e:
                    logger.error(f"Failed to load calibration from {file_path}: {e}. Using defaults.")
            else:
                logger.info(f"Calibration file {file_path} not found. Using defaults: scale={self.scale:.4f}, shift={self.shift:.4f}")
                
    def save_to_json(self, file_path="calibration.json"):
        with self.lock:
            try:
                data = {
                    "scale": self.scale,
                    "shift": self.shift,
                    "timestamp": time.time()
                }
                with open(file_path, 'w') as f:
                    json.dump(data, f, indent=4)
                logger.info(f"Saved calibration to {file_path}: scale={self.scale:.4f}, shift={self.shift:.4f}")
                return True
            except Exception as e:
                logger.error(f"Failed to save calibration to {file_path}: {e}")
                return False

    def adjust_scale(self, delta):
        with self.lock:
            self.scale = max(0.1, self.scale + delta)

    def adjust_shift(self, delta):
        with self.lock:
            self.shift = self.shift + delta
            
    def get_params(self):
        with self.lock:
            return self.scale, self.shift


class FrameBuffer:
    """Thread-safe frame buffer that holds only the latest frame, dropping older ones to guarantee low latency."""
    def __init__(self):
        self.frame = None
        self.lock = threading.Lock()
        self.new_frame_event = threading.Event()
        
    def set(self, frame):
        with self.lock:
            self.frame = frame
        self.new_frame_event.set()
        
    def get(self):
        with self.lock:
            return self.frame
            
    def wait_for_new_frame(self, timeout=None):
        """Wait until a new frame is available. Returns True if frame is set, False if timeout occurs."""
        flag = self.new_frame_event.wait(timeout)
        if flag:
            self.new_frame_event.clear()
        return flag


class WebDashboardConnector:
    """Manages thread-safe queues and callback hooks to interface the vision pipeline with a future web dashboard."""
    def __init__(self, max_queue_size=3):
        self.frame_queue = queue.Queue(maxsize=max_queue_size)
        self.metadata_queue = queue.Queue(maxsize=max_queue_size)
        self.latest_data_lock = threading.Lock()
        self.latest_jpeg = None
        self.latest_metadata = {}
        
    def push_data(self, jpeg_bytes, metadata):
        """Pushes the latest JPEG frame and detection metadata to queues and updates the latest cache."""
        with self.latest_data_lock:
            self.latest_jpeg = jpeg_bytes
            self.latest_metadata = metadata
            
        # Push to queues (non-blocking, dropping older frames if full to maintain liveness)
        # Handle frame queue
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self.frame_queue.put_nowait(jpeg_bytes)
        except queue.Full:
            pass
            
        # Handle metadata queue
        if self.metadata_queue.full():
            try:
                self.metadata_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self.metadata_queue.put_nowait(metadata)
        except queue.Full:
            pass

    def get_latest_data(self):
        """Retrieves the latest frame and metadata for web rendering."""
        with self.latest_data_lock:
            return self.latest_jpeg, self.latest_metadata
