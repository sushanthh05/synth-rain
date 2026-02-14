import cv2
import torch
import numpy as np
import os
from tqdm import tqdm

# Load MiDaS (small model - fast on CPU)
model_type = "MiDaS_small"  
midas = torch.hub.load("intel-isl/MiDaS", model_type)
midas.eval()

# Transform
transforms = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

def estimate_depth(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_batch = transforms(img).to(torch.device("cpu"))
    
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    
    depth = prediction.cpu().numpy()
    depth = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth = np.uint8(depth)
    return depth  # 0 = far, 255 = near

# Process all your images
input_dir = 'clear_cityscapes_resized/images/train'
output_dir = 'clear_cityscapes_resized/depth/train'
os.makedirs(output_dir, exist_ok=True)

for fname in tqdm(os.listdir(input_dir)):
    if not fname.lower().endswith('.jpg'):
        continue
    img_path = os.path.join(input_dir, fname)
    depth = estimate_depth(img_path)
    cv2.imwrite(os.path.join(output_dir, fname.replace('.jpg', '_depth.png')), depth)