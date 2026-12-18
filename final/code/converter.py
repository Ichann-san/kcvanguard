"""
export_model.py
Converts PyTorch ResNet50 model to ONNX (and TFLite) for lightweight deployment.
Requires: pip install torch torchvision onnx onnxruntime tf2onnx tensorflow
"""

import torch
import torchvision.models as models
import torch.nn as nn
import onnx
import subprocess

# 1. Rebuild the exact Student Model architecture
print("[1/4] Loading PyTorch model architecture...")
model = models.resnet50(weights=None)
num_ftrs = model.fc.in_features
# Ensure this matches your training head!
model.fc = nn.Sequential(
    nn.Linear(num_ftrs, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 1),
    nn.Sigmoid()
)

# Load the trained weights (map_location='cpu' ensures it works on your friend's laptop or yours)
print("Loading trained weights...")
model.load_state_dict(torch.load('best_student_model.pth', map_location=torch.device('cpu')))
model.eval() # Set to evaluation mode!

# 2. Export to ONNX
print("[2/4] Exporting to ONNX format...")
dummy_input = torch.randn(1, 3, 224, 224) # Standard ResNet50 input size
onnx_path = "student_model.onnx"

torch.onnx.export(
    model, 
    dummy_input, 
    onnx_path,
    export_params=True,
    opset_version=13,          # Stable ONNX opset
    do_constant_folding=True,  # Optimizes the graph
    input_names=['input'],     # Define input layer name
    output_names=['output'],   # Define output layer name
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)
print(f"✅ ONNX model saved successfully to: {onnx_path}")

# 3. Test ONNX Model (Sanity Check)
print("[3/4] Verifying ONNX model integrity...")
onnx_model = onnx.load(onnx_path)
onnx.checker.check_model(onnx_model)
print("✅ ONNX model is valid.")

# 4. (Optional) Convert ONNX to TFLite using tf2onnx
print("[4/4] Converting ONNX to TFLite (Optional but recommended)...")
tflite_path = "student_model.tflite"
try:
    # Runs the tf2onnx command line tool inside python
    subprocess.run([
        "python", "-m", "tf2onnx.convert", 
        "--opset", "13", 
        "--tflite", 
        "--inputs", "input", 
        "--outputs", "output", 
        "--onnx", onnx_path, 
        "--output", tflite_path
    ], check=True)
    print(f"✅ TFLite model saved successfully to: {tflite_path}")
except Exception as e:
    print(f"⚠️ TFLite conversion failed (You can just use the ONNX file for Azure). Error: {e}")

print("🎉 Export process complete!")