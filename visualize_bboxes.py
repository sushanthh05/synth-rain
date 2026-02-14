import os
import cv2
import matplotlib.pyplot as plt
import random

def read_yolo_annotation(txt_path, img_width, img_height):
    boxes = []
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id, x_center, y_center, w, h = map(float, parts)
            x_center *= img_width
            y_center *= img_height
            w *= img_width
            h *= img_height
            x1 = int(x_center - w / 2)
            y1 = int(y_center - h / 2)
            x2 = int(x_center + w / 2)
            y2 = int(y_center + h / 2)
            boxes.append((int(class_id), x1, y1, x2, y2))
    return boxes

def visualize_bboxes(image_dir, label_dir, output_dir, sample_size=20, class_names=None, condition=None):
    os.makedirs(output_dir, exist_ok=True)
    images = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png'))]
    sample_images = random.sample(images, min(sample_size, len(images)))
    for img_name in sample_images:
        img_path = os.path.join(image_dir, img_name)
        # Construct label name: remove _rain_{condition} from base_name
        base_name = os.path.splitext(img_name)[0]
        if f"_rain_{condition}" in base_name:
            base_name = base_name.replace(f"_rain_{condition}", "")
        label_name = f"{base_name}_rain_{condition}.txt"
        label_path = os.path.join(label_dir, label_name)
        img = cv2.imread(img_path)
        if img is None or not os.path.exists(label_path):
            continue
        img_height, img_width = img.shape[:2]
        boxes = read_yolo_annotation(label_path, img_width, img_height)
        for class_id, x1, y1, x2, y2 in boxes:
            color = (0, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            if class_names:
                label = class_names[class_id] if class_id < len(class_names) else str(class_id)
                cv2.putText(img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        out_path = os.path.join(output_dir, img_name)
        cv2.imwrite(out_path, img)
        # Optionally show with matplotlib
        # plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        # plt.title(img_name)
        # plt.show()
    print(f"Saved {len(sample_images)} images with bounding boxes to {output_dir}")

if __name__ == "__main__":
    # Example usage for daylight and night datasets
    # Adjust these paths as needed
    base_dirs = ["daylight", "night"]
    conditions = ["heavy", "light", "medium"]
    class_names = []
    if os.path.exists("classes.txt"):
        with open("classes.txt") as f:
            class_names = [line.strip() for line in f if line.strip()]
    
    for base_dir in base_dirs:
        label_dir = os.path.join(base_dir, "labels")
        for condition in conditions:
            image_dir = os.path.join(base_dir, condition)
            output_dir = f"bbox_visualization_samples_{base_dir}_{condition}"
            # Filter labels that match the condition
            all_labels = os.listdir(label_dir)
            matching_labels = [l for l in all_labels if f"_{condition}.txt" in l]
            # But since visualize_bboxes expects label_dir to contain only matching labels, we need to adjust
            # For simplicity, modify visualize_bboxes to filter labels
            visualize_bboxes(image_dir, label_dir, output_dir, sample_size=10, class_names=class_names, condition=condition)
