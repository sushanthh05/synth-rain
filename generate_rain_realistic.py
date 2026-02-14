"""
Realistic Rain Generator v11 — FINAL TUNED
===========================================
Strong, visible wet road reflections in ALL severities (especially light)
"""
import cv2
import numpy as np
import os
import random
import csv
import shutil
from tqdm import tqdm

def load_depth(depth_path):
    d = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
    if d is None:
        return np.ones((720, 1280), dtype=np.float32) * 0.5
    d = d.astype(np.float32) / 255.0
    d = 1.0 - d
    return cv2.GaussianBlur(d, (21, 21), 0)

def make_ground_mask(img_f, depth, h, w):
    """Road mask covering entire road from horizon to bottom."""
    # Vertical position: road starts ~35% down, full strength by ~50%
    y = np.linspace(0, 1, h, dtype=np.float32).reshape(-1, 1)
    y_w = np.clip((y - 0.32) / 0.20, 0, 1)  # 0 above 32%, ramps to 1 by 52%

    # Near pixels from depth map
    near_w = np.clip(1.0 - depth * 1.5, 0, 1)

    # Color cue: low saturation + medium value = road
    hsv = cv2.cvtColor((np.clip(img_f, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    road_c = (1.0 - np.clip(sat * 2.5, 0, 1)) * np.clip(1.0 - abs(val - 0.40) * 3.0, 0, 1)

    # Combine — vertical position is dominant so mask covers full road
    mask = y_w * 0.50 + near_w * 0.25 + road_c * 0.25
    mask = cv2.GaussianBlur(mask, (51, 51), 0)

    # Hard kill sky (above 30%)
    sky_top = int(h * 0.28)
    sky_bot = int(h * 0.36)
    sky = np.ones((h, w), dtype=np.float32)
    sky[:sky_top, :] = 0.0
    sky[sky_top:sky_bot, :] = np.linspace(0, 1, sky_bot - sky_top).reshape(-1, 1)
    return np.clip(mask * sky, 0, 1)

def make_reflection(img_f, h, w, severity):
    """
    Mirror the scene at the horizon line (~40% down) so buildings
    reflect correctly onto the road below. Keeps building details sharp.
    """
    horizon = int(h * 0.40)  # approximate horizon line

    # Take everything above horizon as reflection source
    above = img_f[:horizon, :, :].copy()

    # Flip vertically — bottom of 'above' (horizon) becomes top of reflection
    flipped = cv2.flip(above, 0)

    # Reflection sits below horizon, stretching to fill road area
    road_h = h - horizon
    reflected_on_road = cv2.resize(flipped, (w, road_h), interpolation=cv2.INTER_LINEAR)

    # Build full-frame reflection image (sky part = black, road part = reflection)
    ref = np.zeros_like(img_f)
    ref[horizon:, :, :] = reflected_on_road

    # Blur: much lighter than before — keep building details visible
    # Wet roads show recognizable reflections, not muddy blobs
    blur_kh = {'light': 11, 'medium': 17, 'heavy': 25}[severity]
    blur_kw = {'light': 3, 'medium': 5, 'heavy': 7}[severity]
    ref = cv2.GaussianBlur(ref, (blur_kw, blur_kh), 0)

    # Very subtle ripple (reduce amplitude from 2.5/1.5 to 1.0/0.8)
    xs = np.arange(w, dtype=np.float32).reshape(1, -1).repeat(h, 0)
    ys = np.arange(h, dtype=np.float32).reshape(-1, 1).repeat(w, 1)
    phase = random.uniform(0, 2 * np.pi)
    xs += np.sin(ys * 0.12 + phase) * 1.0
    ys += np.cos(xs * 0.04) * 0.8
    ref = cv2.remap(ref, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    return np.clip(ref, 0, 1)

def apply_wet_road(img_f, gmask, reflected, wetness, severity):
    """
    Wet road with IRREGULAR wetness patches for natural look.
    Creates variation so some areas are wetter/shinier than others.
    """
    h, w = img_f.shape[:2]
    gm = gmask[:, :, np.newaxis]

    # Darken wet road (water absorbs light)
    darken_str = {'light': 0.22, 'medium': 0.32, 'heavy': 0.40}[severity]
    darken = 1.0 - gm * wetness * darken_str
    img_f *= darken

    # Create irregular wetness map — real roads have uneven water coverage
    # Use Perlin-noise-like multi-scale pattern
    wet_var = np.zeros((h, w), dtype=np.float32)
    # Large patches
    noise_large = np.random.randn(h // 32, w // 32).astype(np.float32)
    noise_large = cv2.resize(noise_large, (w, h), interpolation=cv2.INTER_CUBIC)
    # Medium patches  
    noise_med = np.random.randn(h // 16, w // 16).astype(np.float32)
    noise_med = cv2.resize(noise_med, (w, h), interpolation=cv2.INTER_CUBIC)
    # Combine and normalize to [0.6, 1.4] range (variation around 1.0)
    wet_var = noise_large * 0.6 + noise_med * 0.4
    wet_var = cv2.GaussianBlur(wet_var, (41, 41), 0)
    wet_var = (wet_var - wet_var.min()) / (wet_var.max() - wet_var.min() + 1e-8)
    wet_var = wet_var * 0.8 + 0.6  # [0.6, 1.4]

    # Fresnel: slight increase for far road (realistic physics)
    fresnel = np.ones((h, 1), dtype=np.float32)
    road_start = int(h * 0.40)
    road_end = int(h * 0.85)
    fresnel[road_start:road_end] = np.linspace(1.15, 0.95, road_end - road_start).reshape(-1, 1)
    fresnel[road_end:] = np.linspace(0.95, 0.75, h - road_end).reshape(-1, 1)

    # Base reflection strength (boosted for light rain)
    base_strength = {
        'light':   random.uniform(0.35, 0.48),
        'medium':  random.uniform(0.42, 0.55),
        'heavy':   random.uniform(0.48, 0.62),
    }[severity]

    # Combine all factors: ground_mask * wetness_variation * fresnel * base
    alpha = gmask[:, :, np.newaxis] * wet_var[:, :, np.newaxis] * fresnel[:, :, np.newaxis] * base_strength

    # Blend reflection (slightly brighter for specular look)
    bright_ref = np.clip(reflected * 1.15, 0, 1)
    img_f = img_f * (1 - alpha) + bright_ref * alpha
    return np.clip(img_f, 0, 1)

def add_specular(img_f, gmask, wetness, severity):
    lum = 0.114 * img_f[:,:,0] + 0.587 * img_f[:,:,1] + 0.299 * img_f[:,:,2]
    bright = np.clip((lum - 0.42) / 0.38, 0, 1)
    spec = cv2.flip(bright, 0)
    spec = cv2.GaussianBlur(spec, (9, 75), 0)
    s = wetness * {'light': 0.12, 'medium': 0.20, 'heavy': 0.26}[severity]
    spec_rgb = (spec * gmask)[:,:,np.newaxis] * np.array([0.92, 0.95, 1.00]) * s
    return np.clip(img_f + spec_rgb, 0, 1)

def add_puddles(img_f, gmask, reflected, wetness, severity):
    if severity == 'light':
        return img_f
    h, w = img_f.shape[:2]
    n = {'medium': random.randint(3,8), 'heavy': random.randint(7,16)}[severity]
    puddle_mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(n):
        cx = random.randint(int(w*0.12), int(w*0.88))
        cy = random.randint(int(h*0.55), h-25)
        rx = random.randint(50, int(130 + wetness*150))
        ry = random.randint(12, int(30 + wetness*35))
        p = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(p, (cx, cy), (rx, ry), random.uniform(-10,10), 0, 360, 1.0, -1)
        p = cv2.GaussianBlur(p, (25, 25), 0) * gmask
        puddle_mask = np.maximum(puddle_mask, p)
    pa = puddle_mask[:,:,np.newaxis]
    img_f *= (1 - pa * 0.28)
    puddle_ref = cv2.GaussianBlur(reflected, (5,5), 0)
    puddle_ref = np.clip(puddle_ref * 1.25, 0, 1)
    rs = {'medium': 0.58, 'heavy': 0.52}[severity]
    img_f = img_f * (1 - pa * rs) + puddle_ref * (pa * rs)
    return np.clip(img_f, 0, 1)

# Rain streaks (unchanged from v10 — already good)
def make_rain_streaks(h, w, density, len_min, len_max, ang_min, ang_max, intensity, depth, env_map):
    num = int(density * (h * w) / 600000)
    dots = np.zeros((h, w), dtype=np.float32)
    xs = np.random.randint(0, w, num)
    ys = np.random.randint(0, h, num)
    np.maximum.at(dots, (ys, xs), np.random.uniform(0.3, 1.0, num).astype(np.float32))
    ang = random.uniform(ang_min, ang_max)
    length = random.randint(len_min, len_max)
    kernel = np.zeros((length, length), dtype=np.float32)
    c = length // 2
    rad = np.radians(ang)
    ts = (np.arange(length) - length / 2.0) / length
    kx = np.rint(c + ts * length * np.sin(rad)).astype(int)
    ky = np.rint(c + ts * length * np.cos(rad)).astype(int)
    ok = (kx >= 0) & (kx < length) & (ky >= 0) & (ky < length)
    kernel[ky[ok], kx[ok]] = 1.0
    kernel /= kernel.sum() + 1e-8
    streaks = cv2.filter2D(dots, -1, kernel)
    streaks /= streaks.max() + 1e-8
    streaks = cv2.GaussianBlur(streaks, (3, 3), 0.7)
    dc = np.clip(depth * 2.0, 0, 1)
    rain = streaks * env_map * (1.0 - dc * 0.3) * intensity
    return np.stack([rain * 0.88, rain * 0.92, rain * 1.00], axis=-1)

def apply_haze(img_f, depth, vis):
    dc = np.clip(depth * 2.0, 0, 1)[:,:,np.newaxis]
    haze = np.array([0.72, 0.73, 0.76], dtype=np.float32)
    a = dc * (1 - vis) * 0.48
    return np.clip(img_f * (1 - a) + haze * a, 0, 1)

# ================================================================
# Main
# ================================================================
def generate(img_path, depth_path, label_path, out_dir, writer, severity):
    img = cv2.imread(img_path)
    if img is None: return
    img = cv2.resize(img, (1280, 720))
    h, w = img.shape[:2]
    depth = load_depth(depth_path)
    seed = random.randint(0, 99999999)
    random.seed(seed); np.random.seed(seed)

    # Severity params (light now has strong reflection)
    P = {
        'light':   dict(den=(400,900), ln=(45,90), an=(-5,5), vis=(0.85,0.95), wet=(0.30,0.48), strk=(0.75,1.05), blur=3, att=(0.89,0.94), sc=(2,4)),
        'medium':  dict(den=(900,2200), ln=(50,110), an=(-10,10), vis=(0.65,0.85), wet=(0.52,0.70), strk=(0.85,1.20), blur=3, att=(0.80,0.88), sc=(5,7)),
        'heavy':   dict(den=(1800,3500), ln=(55,130), an=(-15,15), vis=(0.45,0.65), wet=(0.68,0.88), strk=(0.92,1.35), blur=5, att=(0.72,0.82), sc=(8,10)),
    }[severity]

    density = random.randint(*P['den'])
    len_min, len_max = P['ln']
    ang_min, ang_max = P['an']
    vis = random.uniform(*P['vis'])
    wetness = random.uniform(*P['wet'])
    streak_int = random.uniform(*P['strk'])
    blur_k = P['blur']
    atten = random.uniform(*P['att'])
    score = random.randint(*P['sc'])

    img_f = img.astype(np.float32) / 255.0
    img_f *= atten

    gmask = make_ground_mask(img_f, depth, h, w)
    reflected = make_reflection(img_f, h, w, severity)

    img_f = apply_wet_road(img_f, gmask, reflected, wetness, severity)
    img_f = add_specular(img_f, gmask, wetness, severity)
    img_f = add_puddles(img_f, gmask, reflected, wetness, severity)

    lum = 0.114*img_f[:,:,0] + 0.587*img_f[:,:,1] + 0.299*img_f[:,:,2]
    env = cv2.GaussianBlur(lum, (65,65), 0)
    env = np.clip(env / (env.mean()+1e-6), 0.5, 1.3)

    rain_rgb = make_rain_streaks(h, w, density, len_min, len_max, ang_min, ang_max, streak_int, depth, env)
    img_f = np.clip(img_f + rain_rgb * 0.45, 0, 1)

    img_f = cv2.GaussianBlur(img_f, (blur_k, blur_k), 0)
    img_f = apply_haze(img_f, depth, vis)

    result = np.clip(img_f * 255, 0, 255).astype(np.uint8)
    base = os.path.basename(img_path).replace('.jpg', f'_rain_{severity}.jpg')
    cv2.imwrite(os.path.join(out_dir, base), result, [cv2.IMWRITE_JPEG_QUALITY, 92])

    writer.writerow([base, 'rain', severity, score, density, f"{len_min}-{len_max}", '1',
                     f"{ang_min} to {ang_max}", f"{vis:.3f}", f"{wetness:.3f}", f"{atten:.3f}", seed])

    lbl = os.path.basename(img_path).replace('.jpg', '.txt')
    src = os.path.join('clear_cityscapes_resized/labels_fixed/train', lbl)
    if os.path.exists(src):
        shutil.copy(src, os.path.join(out_dir, lbl.replace('.txt', f'_rain_{severity}.txt')))

if __name__ == "__main__":
    CLEAR_DIR = 'clear_cityscapes_resized/images/train'
    DEPTH_DIR = 'clear_cityscapes_resized/depth/train'
    LABEL_DIR = 'clear_cityscapes_resized/labels_fixed/train'
    OUT_DIR = 'rainy_v11_final'
    os.makedirs(OUT_DIR, exist_ok=True)

    meta = os.path.join(OUT_DIR, 'metadata.csv')
    with open(meta, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['filename','weather','severity','score','density','length_px','width_px','angle_deg','vis','wetness','atten','seed'])

        images = [f for f in os.listdir(CLEAR_DIR) if f.endswith('.jpg')]
        # Processing ALL images
        selected = images[:]

        for im in tqdm(selected):
            ip = os.path.join(CLEAR_DIR, im)
            stem = os.path.splitext(im)[0]
            dp = os.path.join(DEPTH_DIR, stem + '_depth.png')
            lp = os.path.join(LABEL_DIR, stem + '.txt')
            for s in ['light', 'medium', 'heavy']:
                generate(ip, dp, lp, OUT_DIR, w, s)

    print(f"\nDone! Final dataset in '{OUT_DIR}'")
    print("Light rain now has strong visible reflections.")