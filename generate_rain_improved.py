import cv2
import numpy as np
import os
import random
import csv
from tqdm import tqdm

def generate_rain_streaks(height, width, density, len_min, len_max, wid_min, wid_max, ang_min, ang_max, seed):
    random.seed(seed)
    np.random.seed(seed)
    streaks = np.zeros((height, width), dtype=np.uint8)
    num_streaks = int(density * (height * width) / 800000 * random.uniform(0.9, 1.3))  # adjusted scaling for more visibility
    for _ in range(num_streaks):
        x = random.randint(0, width - 1)
        y = random.randint(-len_max//2, height - len_max//2)  # allow streaks starting above image
        angle = random.uniform(ang_min, ang_max)
        length = random.randint(len_min, len_max)
        thickness = random.randint(wid_min, wid_max)
        dx = int(length * np.cos(np.radians(angle)))
        dy = int(length * np.sin(np.radians(angle)))
        x2 = min(max(x + dx, 0), width - 1)
        y2 = min(max(y + dy, 0), height - 1)
        cv2.line(streaks, (x, y), (x2, y2), 255, thickness)
    return streaks

def add_wet_reflection(img, wetness):
    h, w = img.shape[:2]
    reflection = img[h//2:, :, :].copy()
    reflection = cv2.flip(reflection, 0)
    reflection = cv2.GaussianBlur(reflection, (35, 35), sigmaX=0)  # stronger blur
    alpha = 0.25 + wetness * 0.45  # much stronger in heavy rain
    lower = img[h//2:, :, :]
    blended = cv2.addWeighted(lower, 1 - alpha, reflection, alpha, gamma=0)
    img[h//2:, :, :] = blended
    return img

def add_rain(image_path, output_dir, metadata_writer, severity='light'):
    img = cv2.imread(image_path)
    if img is None:
        return

    img = cv2.resize(img, (1280, 720))
    h, w = img.shape[:2]

    seed = random.randint(0, 99999999)

    if severity == 'light':
        density = random.randint(80, 180)  # slightly higher for visibility
        len_min, len_max = 12, 28
        wid_min, wid_max = 1, 3
        ang_min, ang_max = -12, 12
        visibility = random.uniform(0.82, 0.94)
        wetness = random.uniform(0.25, 0.45)
        blur_ksize = (3, 3)
        score = random.randint(2, 4)
    elif severity == 'medium':
        density = random.randint(180, 500)
        len_min, len_max = 28, 55
        wid_min, wid_max = 1, 4
        ang_min, ang_max = -22, 22
        visibility = random.uniform(0.60, 0.82)
        wetness = random.uniform(0.45, 0.75)
        blur_ksize = (5, 5)
        score = random.randint(5, 7)
    else:  # heavy
        density = random.randint(500, 1000)
        len_min, len_max = 55, 100
        wid_min, wid_max = 2, 5
        ang_min, ang_max = -35, 35
        visibility = random.uniform(0.35, 0.60)
        wetness = random.uniform(0.75, 1.0)
        blur_ksize = (7, 7)
        score = random.randint(8, 10)

    # Streaks layer
    streaks = generate_rain_streaks(h, w, density, len_min, len_max, wid_min, wid_max, ang_min, ang_max, seed)
    streaks_colored = cv2.cvtColor(streaks, cv2.COLOR_GRAY2BGR)
    streaks_colored[:] = (160, 170, 200)  # darker bluish-gray for better contrast

    # Blend streaks with higher weight
    rainy = cv2.addWeighted(img, 1.0, streaks_colored, 0.50 + wetness*0.25, 0)

    # Blur
    rainy = cv2.GaussianBlur(rainy, blur_ksize, 0)

    # Visibility reduction: multiply + slight haze layer
    rainy = (rainy.astype(float) * visibility).astype(np.uint8)
    haze = np.full_like(rainy, (180, 180, 200), dtype=np.uint8)
    rainy = cv2.addWeighted(rainy, 0.85, haze, 0.15, 0)

    # Wet reflection
    rainy = add_wet_reflection(rainy, wetness)

    # Slight contrast boost for wetness pop
    rainy = cv2.convertScaleAbs(rainy, alpha=1.08, beta=-10)

    # Save
    base_name = os.path.basename(image_path).replace('.jpg', f'_rain_{severity}.jpg')
    out_path = os.path.join(output_dir, base_name)
    cv2.imwrite(out_path, rainy, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Metadata (simplified but covers PDF)
    metadata_writer.writerow([
        base_name,
        'rain',
        severity,
        score,
        f"{density} streaks/m²",
        f"{len_min}-{len_max} px",
        f"{wid_min}-{wid_max} px",
        f"{ang_min}° to {ang_max}°",
        f"{visibility:.3f}",
        f"{wetness:.3f}",
        seed
    ])

    # Copy label
    label_name = os.path.basename(image_path).replace('.jpg', '.txt')
    src_label = os.path.join('clear_cityscapes_resized/labels_fixed/train', label_name)
    dst_label = os.path.join(output_dir, label_name.replace('.txt', f'_rain_{severity}.txt'))
    if os.path.exists(src_label):
        with open(src_label, 'r') as fsrc, open(dst_label, 'w') as fdst:
            fdst.write(fsrc.read())

# Main - small test again
if __name__ == "__main__":
    clear_dir = 'clear_cityscapes_resized/images/train'
    output_base = 'rainy_test_improved'
    os.makedirs(output_base, exist_ok=True)

    metadata_path = os.path.join(output_base, 'metadata.csv')
    with open(metadata_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['filename', 'weather', 'severity', 'severity_score',
                         'density', 'length_range', 'width_range',
                         'angle_range', 'visibility', 'wetness', 'seed'])

        images = [f for f in os.listdir(clear_dir) if f.lower().endswith('.jpg')]
        test_images = images[:5]  # change to images for full run

        for img_file in tqdm(test_images):
            img_path = os.path.join(clear_dir, img_file)
            for sev in ['light', 'medium', 'heavy']:
                add_rain(img_path, output_base, writer, sev)

    print(f"\nDone! 15 images saved in '{output_base}'")
    print(f"Check metadata.csv and compare light/medium/heavy versions.")