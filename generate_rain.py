import cv2
import numpy as np
import os
import random
import csv
from tqdm import tqdm

# ────────────────────────────────────────────────
# Helper: Generate rain streaks
# ────────────────────────────────────────────────
def generate_rain_streaks(height, width, density, len_min, len_max, wid_min, wid_max, ang_min, ang_max, seed):
    random.seed(seed)
    np.random.seed(seed)
    
    streaks = np.zeros((height, width), dtype=np.uint8)
    # number of streaks ≈ density * area (scaled)
    num_streaks = int(density * (height * width) / 1_000_000 * random.uniform(0.9, 1.1))
    
    for _ in range(num_streaks):
        x = random.randint(0, width - 1)
        y = random.randint(0, height - len_max)
        angle = random.uniform(ang_min, ang_max)
        length = random.randint(len_min, len_max)
        thickness = random.randint(wid_min, wid_max)
        
        dx = int(length * np.cos(np.radians(angle)))
        dy = int(length * np.sin(np.radians(angle)))
        
        x2 = min(max(x + dx, 0), width - 1)
        y2 = min(max(y + dy, 0), height - 1)
        
        cv2.line(streaks, (x, y), (x2, y2), 255, thickness)
    
    return streaks


# ────────────────────────────────────────────────
# Helper: Add simple wet road reflection
# ────────────────────────────────────────────────
def add_wet_reflection(img, wetness):
    h, w = img.shape[:2]
    # Take lower half as reflection source
    reflection = img[h//2:, :, :].copy()
    # Flip vertically
    reflection = cv2.flip(reflection, 0)
    # Blur strongly
    reflection = cv2.GaussianBlur(reflection, (25, 25), 0)
    # Blend with low opacity
    alpha = 0.10 + wetness * 0.25
    lower = img[h//2:, :, :]
    blended = cv2.addWeighted(lower, 1 - alpha, reflection, alpha, 0)
    img[h//2:, :, :] = blended
    return img


# ────────────────────────────────────────────────
# Main rain function
# ────────────────────────────────────────────────
def add_rain(image_path, output_dir, metadata_writer, severity='light'):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Cannot read {image_path}")
        return

    # Ensure size (should already be 1280×720)
    img = cv2.resize(img, (1280, 720))

    h, w = img.shape[:2]

    # ──────── Set parameters according to severity ────────
    seed = random.randint(0, 99999999)

    if severity == 'light':
        density = random.randint(50, 150)
        len_min, len_max = 10, 25
        wid_min, wid_max = 1, 2
        ang_min, ang_max = -10, 10
        visibility = random.uniform(0.85, 0.95)
        wetness = random.uniform(0.2, 0.4)
        blur_size = 3
        severity_score = random.randint(2, 4)
    elif severity == 'medium':
        density = random.randint(150, 400)
        len_min, len_max = 25, 50
        wid_min, wid_max = 1, 3
        ang_min, ang_max = -20, 20
        visibility = random.uniform(0.65, 0.85)
        wetness = random.uniform(0.4, 0.7)
        blur_size = 5
        severity_score = random.randint(5, 7)
    else:  # heavy
        density = random.randint(400, 800)
        len_min, len_max = 50, 90
        wid_min, wid_max = 2, 4
        ang_min, ang_max = -30, 30
        visibility = random.uniform(0.40, 0.65)
        wetness = random.uniform(0.7, 1.0)
        blur_size = 7
        severity_score = random.randint(8, 10)

    # Generate streaks
    streaks = generate_rain_streaks(h, w, density, len_min, len_max, wid_min, wid_max, ang_min, ang_max, seed)
    streaks_colored = cv2.cvtColor(streaks, cv2.COLOR_GRAY2BGR)
    streaks_colored[:] = (210, 210, 230)  # light cyan-blue rain color

    # Blend rain streaks
    rainy = cv2.addWeighted(img, 1.0, streaks_colored, 0.35, 0)

    # Slight blur
    rainy = cv2.GaussianBlur(rainy, (blur_size, blur_size), 0)

    # Reduce visibility (haze)
    rainy = (rainy.astype(float) * visibility).astype(np.uint8)

    # Add wet reflection
    rainy = add_wet_reflection(rainy, wetness)

    # Save rainy image
    base_name = os.path.basename(image_path).replace('.jpg', f'_rain_{severity}.jpg')
    out_path = os.path.join(output_dir, base_name)
    cv2.imwrite(out_path, rainy, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Save metadata row
    metadata_writer.writerow([
        base_name,
        'rain',
        severity,
        severity_score,
        density,
        f"{len_min}-{len_max}",
        f"{wid_min}-{wid_max}",
        f"{ang_min} to {ang_max}",
        f"{visibility:.3f}",
        f"{wetness:.3f}",
        seed
    ])

    # Copy label file (unchanged)
    label_name = os.path.basename(image_path).replace('.jpg', '.txt')
    src_label = os.path.join('clear_cityscapes_resized/labels_fixed/train', label_name)
    dst_label = os.path.join(output_dir, label_name.replace('.txt', f'_rain_{severity}.txt'))
    if os.path.exists(src_label):
        with open(src_label, 'r') as f_in:
            with open(dst_label, 'w') as f_out:
                f_out.write(f_in.read())


# ────────────────────────────────────────────────
# Main execution – small test (5 images)
# ────────────────────────────────────────────────
if __name__ == "__main__":
    clear_image_dir = 'clear_cityscapes_resized/images/train'
    output_folder = 'rainy_test_small'
    os.makedirs(output_folder, exist_ok=True)

    # Create metadata CSV
    csv_path = os.path.join(output_folder, 'metadata.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            'filename', 'weather', 'severity', 'severity_score',
            'streak_density', 'streak_length_range', 'streak_width_range',
            'streak_angle_range', 'visibility', 'wetness', 'seed'
        ])

        # Get list of images (only first 5 for test)
        images = [f for f in os.listdir(clear_image_dir) if f.lower().endswith('.jpg')]
        test_images = images[:5]   # <--- change to images for full run later

        for img_file in tqdm(test_images):
            img_path = os.path.join(clear_image_dir, img_file)
            for sev in ['light', 'medium', 'heavy']:
                add_rain(img_path, output_folder, writer, sev)

    print("\nDone!")
    print(f"Generated 15 images in folder: {output_folder}")
    print(f"Metadata saved: {csv_path}")
    print("Check the images and metadata.csv")