"""
Night Rain Generator v2 — FIXED
================================
Convert daytime clear images to realistic night rain scenes.

Key improvements:
- Moderate darkening (keep 35-50% brightness for object detection)
- Better light source detection (only very bright areas)
- Realistic warm artificial lights (yellow/orange)
- Limited, localized bloom (not washing out entire image)  
- Cool ambient + warm point lights
- Enhanced wet road reflections at night
"""
import cv2
import numpy as np
import os
import random
import csv
import shutil
from tqdm import tqdm


def load_depth(depth_path):
    """Load depth map: 0=near, 1=far"""
    d = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
    if d is None:
        return np.ones((720, 1280), dtype=np.float32) * 0.5
    d = d.astype(np.float32) / 255.0
    d = 1.0 - d
    return cv2.GaussianBlur(d, (21, 21), 0)


def convert_to_night(img_day):
    """
    Convert daytime to night — realistic and visible.
    CRITICAL: Keep objects visible for detection! Don't crush blacks.
    """
    img_f = img_day.astype(np.float32) / 255.0
    
    # 1. Detect bright areas (these will become artificial lights)
    lum = 0.114 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.299 * img_f[:, :, 2]
    
    # Only VERY bright pixels are lights (headlights, windows, signs)
    lights = np.clip((lum - 0.70) / 0.20, 0, 1)
    lights = cv2.GaussianBlur(lights, (5, 5), 0)
    
    # 2. Moderate darkening for night (realistic urban night photography)
    # Keep 40-60% of original brightness - night streets are quite visible
    ambient_level = random.uniform(0.40, 0.60)
    img_night = img_f * ambient_level
    
    # 3. Subtle cool tint (not gloomy blue-gray, just slightly cooler)
    # Slight desaturation for that night photography look
    hsv_temp = cv2.cvtColor((img_night * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    hsv_temp[:, :, 1] = (hsv_temp[:, :, 1] * 0.75).astype(np.uint8)  # Reduce saturation
    img_night = cv2.cvtColor(hsv_temp, cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    
    # Subtle cool color shift (not extreme blue)
    img_night[:, :, 0] *= 1.15  # B - slight blue boost
    img_night[:, :, 1] *= 1.05  # G  
    img_night[:, :, 2] *= 0.88  # R - slight red reduction
    img_night = np.clip(img_night, 0, 1)
    
    # 4. Add back bright areas as warm artificial lights
    # Headlights, streetlights, window lights
    light_mask = lights[:, :, np.newaxis]
    warm_light = np.array([0.40, 0.75, 1.00], dtype=np.float32)  # BGR warm yellow/orange
    artificial_lights = light_mask * warm_light.reshape(1, 1, 3) * random.uniform(0.8, 1.2)
    img_night += artificial_lights
    
    # 5. Add localized bloom around lights (NOT full-screen wash)
    bloom = cv2.GaussianBlur(lights, (41, 41), 0)
    bloom_rgb = bloom[:, :, np.newaxis] * warm_light.reshape(1, 1, 3) * 0.28
    img_night += bloom_rgb

    img_night = np.clip(img_night, 0, 1)

    # 6. Subtle contrast boost (keep dark, lift mid-tones locally)
    hsv = cv2.cvtColor((img_night * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v_eq = clahe.apply(v)
    hsv[:, :, 2] = cv2.addWeighted(v, 0.65, v_eq, 0.35, 0)
    img_night = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    img_night = np.clip(img_night, 0, 1)

    return img_night, lights


# Copy all the rain generation functions from generate_rain_realistic.py
def estimate_road_mask(img_f, depth, h, w):
    """Estimate road pixels."""
    y_w = np.linspace(0, 1, h, dtype=np.float32).reshape(-1, 1)
    y_w = np.clip((y_w - 0.30) / 0.30, 0, 1)
    
    near_w = np.clip(1.0 - depth * 1.8, 0, 1)
    
    hsv = cv2.cvtColor((np.clip(img_f, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    road_color = (1.0 - sat * 2.0) * np.clip(1.0 - abs(val - 0.30) * 4.0, 0, 1)
    
    mask = y_w * 0.40 + near_w * 0.35 + road_color * 0.25
    mask = cv2.GaussianBlur(mask, (51, 51), 0)
    
    h_int, w_int = h, w
    sky_top = int(h_int * 0.28)
    sky_bot = int(h_int * 0.38)
    sky_kill = np.ones((h_int, w_int), dtype=np.float32)
    sky_kill[:sky_top, :] = 0.0
    ramp = np.linspace(0, 1, sky_bot - sky_top)
    sky_kill[sky_top:sky_bot, :] = ramp.reshape(-1, 1)
    
    return np.clip(mask * sky_kill, 0, 1)


def make_reflection(img_f):
    """Create reflection source for wet road."""
    h, w = img_f.shape[:2]
    src_h = int(h * 0.55)
    source = img_f[:src_h, :, :].copy()
    ref = cv2.resize(source, (w, h), interpolation=cv2.INTER_LINEAR)
    ref = cv2.flip(ref, 0)
    
    # Vertical blur (water stretches vertically)
    ref = cv2.GaussianBlur(ref, (5, 31), 0)
    
    # Ripple
    xs = np.arange(w, dtype=np.float32).reshape(1, -1).repeat(h, 0)
    ys = np.arange(h, dtype=np.float32).reshape(-1, 1).repeat(w, 1)
    phase = random.uniform(0, 6.28)
    xs += np.sin(ys * 0.10 + phase) * 2.5
    ys += np.cos(xs * 0.03 + phase) * 1.5
    ref = cv2.remap(ref, xs, ys, cv2.INTER_LINEAR, cv2.BORDER_REFLECT_101)
    
    return np.clip(ref, 0, 1)


def apply_wet_road_night(img_f, gmask, ref, wetness, lights_mask):
    """
    Apply wet road reflections for NIGHT scene.
    Key: Reflections of lights should be VERY visible and bright.
    """
    h, w = img_f.shape[:2]
    gm = gmask[:, :, np.newaxis]
    
    # 1. Darken wet road
    darken = 1.0 - gm * wetness * random.uniform(0.32, 0.48)
    img_f *= darken
    
    # 2. Reflection strength — NIGHT has stronger light reflections
    # Fresnel: stronger for distant road
    fresnel = np.ones((h, 1, 1), dtype=np.float32)
    road_top = int(h * 0.38)
    fresnel[road_top:, :, :] = np.linspace(1.0, 0.48, h - road_top).reshape(-1, 1, 1)
    fresnel[:road_top, :, :] = 0.70
    
    # Night: reflections 1.5x stronger than day
    ref_base = wetness * random.uniform(0.55, 0.80)
    alpha = gm * fresnel * ref_base
    
    # Boost reflection brightness (specular from lights)
    bright_ref = np.clip(ref * 1.35, 0, 1)
    img_f = img_f * (1 - alpha) + bright_ref * alpha
    
    # 3. Extra specular from lights
    light_spec = cv2.flip(lights_mask, 0)
    light_spec = cv2.GaussianBlur(light_spec, (11, 71), 0)
    spec = light_spec[:, :, np.newaxis] * gmask[:, :, np.newaxis] * wetness * 0.50
    warm = np.array([0.40, 0.75, 1.00], dtype=np.float32)
    img_f += spec * warm.reshape(1, 1, 3)
    
    return np.clip(img_f, 0, 1)


def add_puddles_night(img_f, gmask, ref, wetness):
    """Add puddle patches."""
    if wetness < 0.35:
        return img_f
    
    h, w = img_f.shape[:2]
    n = random.randint(4, 12)
    puddle = np.zeros((h, w), dtype=np.float32)
    
    for _ in range(n):
        cx = random.randint(int(w*0.15), int(w*0.85))
        cy = random.randint(int(h*0.55), h - 25)
        rx = random.randint(45, int(110 + wetness * 160))
        ry = random.randint(12, int(28 + wetness * 35))
        pm = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(pm, (cx, cy), (rx, ry), random.uniform(-8, 8), 0, 360, 1.0, -1)
        pm = cv2.GaussianBlur(pm, (25, 25), 0)
        pm *= gmask
        puddle = np.maximum(puddle, pm)
    
    pa = puddle[:, :, np.newaxis]
    img_f *= (1 - pa * 0.28)
    
    puddle_ref = cv2.GaussianBlur(ref, (5, 5), 0)
    puddle_ref = np.clip(puddle_ref * 1.4, 0, 1)  # very bright for night
    ref_str = random.uniform(0.60, 0.90)
    img_f = img_f * (1 - pa * ref_str) + puddle_ref * (pa * ref_str)
    
    return np.clip(img_f, 0, 1)


def generate_rain_streaks(h, w, density, len_min, len_max, ang_min, ang_max, intensity, depth, env_map):
    """Generate rain streak layer."""
    num = int(density * (h * w) / 600000)
    dots = np.zeros((h, w), dtype=np.float32)
    xs = np.random.randint(0, w, num)
    ys = np.random.randint(0, h, num)
    br = np.random.uniform(0.3, 1.0, num).astype(np.float32)
    np.maximum.at(dots, (ys, xs), br)
    
    ang = random.uniform(ang_min, ang_max)
    length = random.randint(len_min, len_max)
    ks = length
    kernel = np.zeros((ks, ks), dtype=np.float32)
    cx, cy = ks // 2, ks // 2
    rad = np.radians(ang)
    dx, dy = np.sin(rad), np.cos(rad)
    ts = (np.arange(ks) - ks / 2.0) / ks
    kxs = np.rint(cx + ts * ks * dx).astype(int)
    kys = np.rint(cy + ts * ks * dy).astype(int)
    valid = (kxs >= 0) & (kxs < ks) & (kys >= 0) & (kys < ks)
    kernel[kys[valid], kxs[valid]] = 1.0
    kernel /= (kernel.sum() + 1e-8)
    
    streaks = cv2.filter2D(dots, -1, kernel)
    streaks = streaks / (streaks.max() + 1e-8)
    streaks = cv2.GaussianBlur(streaks, (3, 3), 0.7)
    
    dc = np.clip(depth * 2.0, 0, 1)
    depth_mod = 1.0 - dc * 0.3
    rain = streaks * env_map * depth_mod * intensity
    
    # Night: rain is blue-white
    return np.stack([rain * 0.95, rain * 0.97, rain * 1.00], axis=-1)


def apply_haze(img_f, depth, vis):
    """Atmospheric haze."""
    dc = np.clip(depth * 2.0, 0, 1)
    haze_c = np.array([0.35, 0.32, 0.28], dtype=np.float32)  # night haze is very dark
    alpha = dc[:, :, np.newaxis] * (1 - vis) * 0.45
    return np.clip(img_f * (1 - alpha) + haze_c.reshape(1, 1, 3) * alpha, 0, 1)


def generate_night_rain(img_path, depth_path, label_path, out_dir, metadata_writer, severity='light'):
    img = cv2.imread(img_path)
    if img is None:
        return
    img = cv2.resize(img, (1280, 720))
    h, w = img.shape[:2]
    
    depth = load_depth(depth_path)
    
    seed = random.randint(0, 99999999)
    random.seed(seed)
    np.random.seed(seed)
    
    # Severity params
    params = {
        'light':  {'density': (420, 950), 'len': (48, 95), 'ang': (-5, 5), 'vis': (0.80, 0.92), 'wet': (0.30, 0.45), 'strk': (0.75, 1.05), 'blur': 3, 'score': (2, 4)},
        'medium': {'density': (950, 2300), 'len': (52, 115), 'ang': (-10, 10), 'vis': (0.60, 0.80), 'wet': (0.55, 0.75), 'strk': (0.90, 1.25), 'blur': 3, 'score': (5, 7)},
        'heavy':  {'density': (1900, 3600), 'len': (58, 135), 'ang': (-15, 15), 'vis': (0.40, 0.60), 'wet': (0.75, 0.95), 'strk': (0.95, 1.45), 'blur': 5, 'score': (8, 10)},
    }[severity]
    
    density = random.randint(*params['density'])
    len_min, len_max = params['len']
    ang_min, ang_max = params['ang']
    vis = random.uniform(*params['vis'])
    wetness = random.uniform(*params['wet'])
    streak_intensity = random.uniform(*params['strk'])
    blur_ksize = params['blur']
    score = random.randint(*params['score'])
    
    # 1. Convert to night
    img_night, lights_mask = convert_to_night(img)
    
    # 2. Estimate road mask (use original image)
    img_for_mask = img.astype(np.float32) / 255.0
    gmask = estimate_road_mask(img_for_mask, depth, h, w)
    
    # 3. Create reflection
    ref = make_reflection(img_night)
    
    # 4. Apply wet road (with extra light specular for night)
    img_night = apply_wet_road_night(img_night, gmask, ref, wetness, lights_mask)
    
    # 5. Puddles
    img_night = add_puddles_night(img_night, gmask, ref, wetness)
    
    # 6. Rain streaks (enhanced near lights)
    lum = 0.114 * img_night[:, :, 0] + 0.587 * img_night[:, :, 1] + 0.299 * img_night[:, :, 2]
    env_map = cv2.GaussianBlur(lum, (65, 65), 0)
    env_map = np.clip(env_map / (env_map.mean() + 1e-6), 0.4, 1.5)
    
    # Enhance environment map near lights (bright rain near headlights)
    light_boost = cv2.GaussianBlur(lights_mask, (31, 31), 0)
    env_map = np.clip(env_map + light_boost * 0.4, 0.4, 1.8)
    
    rain_rgb = generate_rain_streaks(h, w, density, len_min, len_max, ang_min, ang_max,
                                     streak_intensity, depth, env_map)
    img_night += rain_rgb * 0.50  # slightly stronger for night visibility
    img_night = np.clip(img_night, 0, 1)
    
    # 7. Slight blur
    img_night = cv2.GaussianBlur(img_night, (blur_ksize, blur_ksize), 0)
    
    # 8. Haze
    img_night = apply_haze(img_night, depth, vis)
    
    # 9. Final grading
    mu = np.mean(img_night)
    c_loss = 0.032 * (1 - vis)
    img_night = img_night * (1 - c_loss) + mu * c_loss
    
    # Convert & save
    result = np.clip(img_night * 255, 0, 255).astype(np.uint8)
    
    base = os.path.basename(img_path).replace('.jpg', f'_night_rain_{severity}.jpg')
    cv2.imwrite(os.path.join(out_dir, base), result, [cv2.IMWRITE_JPEG_QUALITY, 90])
    
    # Metadata
    metadata_writer.writerow([
        base, 'night_rain', severity, score,
        density, f"{len_min}-{len_max}", '1',
        f"{ang_min} to {ang_max}", f"{vis:.3f}", f"{wetness:.3f}", seed
    ])
    
    # Copy label
    dst_label = os.path.join(os.path.dirname(out_dir), 'labels', base.replace('.jpg', '.txt'))
    if os.path.exists(label_path):
        shutil.copy(label_path, dst_label)


if __name__ == "__main__":
    print("Night Rain Generator v2 — FULL RUN")
    
    CLEAR_DIR = 'clear_cityscapes_resized/images/train'
    DEPTH_DIR = 'clear_cityscapes_resized/depth/train'
    LABEL_DIR = 'clear_cityscapes_resized/labels_fixed/train'
    OUT_DIR = 'night'
    os.makedirs(OUT_DIR, exist_ok=True)
    
    meta_path = os.path.join(OUT_DIR, 'metadata.csv')
    with open(meta_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['filename','weather','severity','score','density',
                    'length_px','width_px','angle_deg','vis','wetness','seed'])
        
        images = [f for f in os.listdir(CLEAR_DIR) if f.endswith('.jpg')]
        
        print(f"Processing {len(images)} images")
        
        for im in tqdm(images):
            ip = os.path.join(CLEAR_DIR, im)
            stem = os.path.splitext(im)[0]
            dp = os.path.join(DEPTH_DIR, stem + '_depth.png')
            lp = os.path.join(LABEL_DIR, stem + '.txt')
            
            for sev in ['light', 'medium', 'heavy']:
                generate_night_rain(ip, dp, lp, os.path.join(OUT_DIR, sev), w, sev)
        
        print(f"\nDone! Check {OUT_DIR}/")
