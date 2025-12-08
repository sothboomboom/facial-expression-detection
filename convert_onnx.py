"""
Convert the best FER (Facial Expression Recognition) model to ONNX format.

This script loads the trained EfficientNet-B0 model and exports it to ONNX format
for deployment in production environments.
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import os

# =====================================================
# Configuration
# =====================================================
MODEL_PATH = 'best_final.pth'  # Path to your trained model
ONNX_PATH = 'fer_model.onnx'   # Output ONNX file path
NUM_CLASSES = 5                 # Number of emotion classes
IMG_SIZE = 224                  # Input image size
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Optional: Set opset version (11 is widely compatible, 17 is more recent)
OPSET_VERSION = 11

def create_model(num_classes=5):
    """
    Create the same model architecture as used in training.
    
    Args:
        num_classes (int): Number of output classes
        
    Returns:
        torch.nn.Module: The model architecture
    """
    # Load EfficientNet-B0 with pretrained weights structure
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=None)  # Don't load pretrained weights
    
    # Replace classifier head with custom head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes)
    )
    
    return model

def convert_to_onnx(model_path, onnx_path, img_size=224, num_classes=5, device='cpu'):
    """
    Convert PyTorch model to ONNX format.
    
    Args:
        model_path (str): Path to the PyTorch model (.pth file)
        onnx_path (str): Output path for ONNX model
        img_size (int): Input image size (default: 224)
        num_classes (int): Number of output classes (default: 5)
        device (str): Device to use for conversion ('cpu' or 'cuda')
    """
    
    # Check if model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    
    # Create model architecture
    model = create_model(num_classes=num_classes)
    
    # Load trained weights
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    
    # Move model to device and set to evaluation mode
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded successfully on {device}")
    print(f"Model architecture: EfficientNet-B0")
    print(f"Number of classes: {num_classes}")
    print(f"Input image size: {img_size}x{img_size}")
    
    # Create dummy input tensor
    # Shape: (batch_size, channels, height, width)
    dummy_input = torch.randn(1, 3, img_size, img_size, device=device)
    
    print(f"\nExporting to ONNX format...")
    print(f"Output path: {onnx_path}")
    
    # Export to ONNX
    torch.onnx.export(
        model,                           # Model to export
        dummy_input,                     # Example input
        onnx_path,                       # Output file path
        export_params=True,              # Store trained weights
        opset_version=OPSET_VERSION,     # ONNX opset version
        do_constant_folding=True,        # Optimize constant folding
        input_names=['input'],           # Input tensor name
        output_names=['output'],         # Output tensor name
        dynamic_axes={                   # Allow dynamic batch size
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✓ Model successfully exported to: {onnx_path}")
    
    # Verify the exported model
    print("\nVerifying ONNX model...")
    try:
        import onnx
        import onnxruntime
        
        # Load and check ONNX model
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX model is valid")
        
        # Check model size
        file_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f"✓ Model size: {file_size_mb:.2f} MB")
        
        # Test inference with ONNX Runtime
        print("\nTesting ONNX Runtime inference...")
        ort_session = onnxruntime.InferenceSession(onnx_path)
        
        # Get input name
        input_name = ort_session.get_inputs()[0].name
        
        # Create test input (numpy array)
        import numpy as np
        test_input = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
        
        # Run inference
        ort_outputs = ort_session.run(None, {input_name: test_input})
        print(f"✓ ONNX Runtime inference successful")
        print(f"  Output shape: {ort_outputs[0].shape}")
        
        # Compare with PyTorch output
        print("\nComparing PyTorch vs ONNX outputs...")
        with torch.no_grad():
            torch_input = torch.from_numpy(test_input).to(device)
            torch_output = model(torch_input).cpu().numpy()
        
        # Calculate difference
        max_diff = np.abs(torch_output - ort_outputs[0]).max()
        print(f"✓ Max difference: {max_diff:.6f}")
        
        if max_diff < 1e-4:
            print("✓ PyTorch and ONNX outputs match closely!")
        else:
            print("⚠ Warning: Outputs differ more than expected")
            
    except ImportError:
        print("⚠ Warning: onnx or onnxruntime not installed")
        print("  Install with: pip install onnx onnxruntime")
        print("  Model exported but verification skipped")
    
    print("\n" + "="*60)
    print("Conversion complete!")
    print("="*60)
    print(f"\nYou can now use the ONNX model at: {onnx_path}")
    print("\nTo use the model in Python:")
    print("  import onnxruntime")
    print("  session = onnxruntime.InferenceSession('fer_model.onnx')")
    print("  outputs = session.run(None, {'input': input_tensor})")

def main():
    """Main function to run the conversion."""
    
    print("="*60)
    print("PyTorch to ONNX Conversion")
    print("="*60)
    print()
    
    # Convert model
    try:
        convert_to_onnx(
            model_path=MODEL_PATH,
            onnx_path=ONNX_PATH,
            img_size=IMG_SIZE,
            num_classes=NUM_CLASSES,
            device=DEVICE
        )
    except Exception as e:
        print(f"\n❌ Error during conversion: {str(e)}")
        raise

if __name__ == "__main__":
    main()