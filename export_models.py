import os
import argparse
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

def export_yolo(output_path="yolov8n.onnx"):
    print("--- Exporting YOLOv8n to ONNX ---")
    # Load PyTorch model
    model = YOLO("yolov8n.pt")
    
    # Export using Ultralytics built-in exporter
    print("Running Ultralytics exporter...")
    path = model.export(format="onnx", imgsz=640, opset=12, simplify=True)
    
    # Rename to desired output path if different
    if os.path.exists(path) and path != output_path:
        if os.path.exists(output_path):
            os.remove(output_path)
        os.rename(path, output_path)
        print(f"Successfully exported YOLOv8n ONNX model to: {output_path}")
    else:
        print(f"YOLOv8n ONNX model available at: {output_path}")

def export_depth_estimator(model_id="depth-anything/Depth-Anything-V2-Small-hf", output_path="depth_anything_v2_small.onnx", input_size=518):
    print(f"\n--- Exporting Depth Estimator ({model_id}) to ONNX ---")
    print(f"Loading weights from Hugging Face: {model_id}...")
    
    # Load model and processor from Hugging Face
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()
    
    print(f"Creating dummy input tensor of shape [1, 3, {input_size}, {input_size}]...")
    dummy_input = torch.randn(1, 3, input_size, input_size)
    
    print("Running PyTorch ONNX exporter...")
    # Standard PyTorch ONNX export
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        dynamic_axes={
            "pixel_values": {0: "batch", 2: "height", 3: "width"},
            "predicted_depth": {0: "batch", 1: "height", 2: "width"}
        },
        opset_version=14
    )
    print(f"Successfully exported Depth model to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLOv8 and Depth Estimation models to ONNX format.")
    parser.add_argument("--yolo-path", type=str, default="yolov8n.onnx", help="Output path for YOLOv8n ONNX model")
    parser.add_argument("--depth-model", type=str, default="depth-anything/Depth-Anything-V2-Small-hf", 
                        choices=["depth-anything/Depth-Anything-V2-Small-hf", "intel/midas-small"],
                        help="Hugging Face repo ID for depth model")
    parser.add_argument("--depth-path", type=str, default="depth_anything_v2_small.onnx", help="Output path for depth ONNX model")
    
    args = parser.parse_args()
    
    # Run exports
    export_yolo(args.yolo_path)
    
    # Determine default input size for depth models
    input_size = 518
    if "midas" in args.depth_model:
        input_size = 256
        if args.depth_path == "depth_anything_v2_small.onnx":
            args.depth_path = "midas_small.onnx"
            
    export_depth_estimator(args.depth_model, args.depth_path, input_size)
    print("\nModel export complete!")
