import os
import cv2
from tqdm import tqdm

def polygon_to_bbox(points, img_width, img_height):
    """
    Convert list of (x,y) normalized points to YOLO bbox: center_x, center_y, width, height
    """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    width = max_x - min_x
    height = max_y - min_y
    
    return center_x, center_y, width, height

def convert_label_file(input_path, output_path, img_width=1280, img_height=720):
    with open(input_path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    i = 0
    while i < len(lines):
        parts = lines[i].strip().split()
        if not parts:
            i += 1
            continue
        
        try:
            class_id = int(parts[0])
        except ValueError:
            i += 1
            continue
        
        # Collect all points for this object (next numbers are x1 y1 x2 y2 ...)
        points = []
        j = 1
        while j < len(parts):
            try:
                x = float(parts[j])
                y = float(parts[j+1])
                points.append((x, y))
                j += 2
            except:
                break
        
        if len(points) >= 3:  # at least triangle for valid bbox
            cx, cy, w, h = polygon_to_bbox(points, img_width, img_height)
            new_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        
        i += 1  # move to next line (assuming one object per line, but handles multi if needed)
    
    if new_lines:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            f.writelines(new_lines)
        return True
    return False

# Main
label_dir = 'clear_cityscapes_resized/labels/train'          # your polygon labels
output_dir = 'clear_cityscapes_resized/labels_fixed/train'   # new bbox labels
image_dir = 'clear_cityscapes_resized/images/train'          # for width/height (fixed 1280x720)

label_files = [f for f in os.listdir(label_dir) if f.endswith('.txt')]

converted_count = 0
for label_file in tqdm(label_files):
    input_path = os.path.join(label_dir, label_file)
    output_path = os.path.join(output_dir, label_file)
    
    # Since all images are resized to 1280x720, use fixed size
    success = convert_label_file(input_path, output_path, img_width=1280, img_height=720)
    if success:
        converted_count += 1

print(f"Converted {converted_count}/{len(label_files)} label files to standard YOLO bbox format.")