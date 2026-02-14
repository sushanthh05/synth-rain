import cv2
import os
from tqdm import tqdm

input_dir = 'clear_cityscapes/images/train'          # your original train images
output_dir = 'clear_cityscapes_resized/images/train' # new folder

os.makedirs(output_dir, exist_ok=True)

image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

for filename in tqdm(image_files):
    input_path = os.path.join(input_dir, filename)
    img = cv2.imread(input_path)
    if img is None:
        print(f"Skipped {filename}")
        continue
    
    # Resize to exactly 1280×720 (may stretch a bit if aspect differs, but ok for now)
    resized = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    
    output_path = os.path.join(output_dir, filename.rsplit('.', 1)[0] + '.jpg')  # force JPEG
    cv2.imwrite(output_path, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    
print("Resizing done!")