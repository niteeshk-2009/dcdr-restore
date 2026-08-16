import os
import torch
from torchvision import transforms
from PIL import Image
from dcdr import SimpleDCDR

def run_inference(input_dir, output_dir, weights_path="final_dcdr_model.pth"):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = SimpleDCDR(scale=2).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    to_pil = transforms.ToPILImage()
    
    valid_exts = ('.png', '.jpg', '.jpeg', '.tif')
    with torch.no_grad():
        for filename in os.listdir(input_dir):
            if filename.lower().endswith(valid_exts):
                img = Image.open(os.path.join(input_dir, filename))
                img_t = transform(img).unsqueeze(0).to(device)
                
                out_t = model(img_t).clamp(0, 1)
                out_img = to_pil(out_t.squeeze(0).cpu())
                out_img.save(os.path.join(output_dir, filename))
                print(f"Processed: {filename}")

if __name__ == "__main__":
    run_inference("test_input", "test_output")
