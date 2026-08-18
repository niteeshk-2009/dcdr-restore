import os
import sys
import torch
import numpy as np
from dcdr import SimpleDCDR

def main():
    # 1. Accept command line arguments exactly as KLA requested
    if len(sys.argv) != 3:
        print("Usage: python run.py <input-dir> <output-dir>")
        sys.exit(1)
        
    input_dir = sys.argv[1]
    output_dir = sys.argv[2]
    
    # 2. Create output directory if it does not exist
    os.makedirs(output_dir, exist_ok=True)
    
    # 3. Load model from the new /models/ directory
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleDCDR(scale=2).to(device)
    
    # Point to the new models folder!
    weights_path = os.path.join("models", "final_dcdr_model.pth")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    
    # 4. Process all .npy files
    for filename in os.listdir(input_dir):
        if filename.endswith(".npy"):
            input_path = os.path.join(input_dir, filename)
            
            # Read the numpy array
            img_array = np.load(input_path)
            
            # Convert to PyTorch Tensor: Add batch and channel dimensions -> (1, 1, H, W)
            # Assuming input is (H, W). If it is (H, W, 1), .squeeze() it first.
            img_tensor = torch.from_numpy(img_array).float().unsqueeze(0).unsqueeze(0).to(device)
            
            # Run Inference
            with torch.no_grad():
                output_tensor = model(img_tensor)
                
            # Convert back to numpy, squeeze down to (H, W), and clamp between [0, 1]
            out_array = output_tensor.squeeze().cpu().numpy()
            out_array = np.clip(out_array, 0.0, 1.0)
            
            # Save exactly as .npy with the exact same filename
            out_path = os.path.join(output_dir, filename)
            np.save(out_path, out_array)
            print(f"Processed: {filename}")

if __name__ == "__main__":
    main()