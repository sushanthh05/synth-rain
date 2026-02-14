"""
Physics-Based Rain Renderer
============================
Uses Columbia University Rain Streak Database (Garg & Nayar, ACM TOG 2006)
to composite real rain streak textures onto clear-weather images.

Physics model:
    I_rainy(x,y) = I_clear(x,y) + Σ [ α_d · T_d(x-xd, y-yd) · E(x,y) ]

where T_d is the normalized streak texture, E is environmental irradiance,
and α_d is a per-drop intensity factor.

Rain streak textures encode the time-integrated radiance of a falling
raindrop during one camera exposure. The drop acts as a tiny refracting
sphere that scatters environmental light into the camera.

Supports: light / medium / heavy severity presets
Output:  JPEG images + YOLO labels + metadata CSV
"""

import cv2
import numpy as np
import os
import random
import csv
from tqdm import tqdm


# ================================================================
#  Rain Streak Texture Database
# ================================================================

class RainStreakDB:
    """
    Loads and manages the Columbia University rainstreakdb.

    Texture naming:  cv{V}_osc{O}.png
        V ∈ {0, 20, 40, 60, 80}  — camera-velocity blur
        O ∈ {0, 1, ..., 9}       — drop oscillation mode

    Sizes: 4, 8, 16, 32 px wide (different physical drop diameters)
    Format: 16-bit grayscale PNG
    """

    def __init__(self, db_path='rainstreakdb/env_light_database'):
        self.db_path = db_path
        self.textures = {}       # {size: [(texture_float, cv, osc), ...]}
        self.norm_coeffs = {}    # {cv: [osc0_coeff, ..., osc9_coeff]}
        self._load_normalization_coeffs()
        self._load_textures()

    # ----------------------------------------------------------
    def _load_normalization_coeffs(self):
        txt_path = os.path.join(self.db_path, 'txt', 'normalized_env_max.txt')
        with open(txt_path, 'r') as f:
            lines = f.read().strip().split('\n')
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith('cv'):
                cv_val = int(line[2:])
                coeffs = [float(x) for x in lines[i + 1].strip().split()]
                self.norm_coeffs[cv_val] = coeffs
                i += 2
            else:
                i += 1
        print(f"  [OK] Normalization coefficients loaded ({len(self.norm_coeffs)} cv values)")

    # ----------------------------------------------------------
    def _load_textures(self):
        total = 0
        for size in [4, 8, 16, 32]:
            size_dir = os.path.join(self.db_path, f'size{size}')
            if not os.path.isdir(size_dir):
                continue
            self.textures[size] = []
            for cv_val in [0, 20, 40, 60, 80]:
                for osc_val in range(10):
                    fname = f'cv{cv_val}_osc{osc_val}.png'
                    fpath = os.path.join(size_dir, fname)
                    tex = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
                    if tex is None:
                        continue
                    # uint16 → float32 [0, 1], apply normalization coefficient
                    tex_f = tex.astype(np.float32) / 65535.0
                    coeff = self.norm_coeffs.get(cv_val, [1.0] * 10)[osc_val]
                    tex_f *= coeff
                    self.textures[size].append((tex_f, cv_val, osc_val))
                    total += 1
            print(f"  [OK] size{size}: {len(self.textures[size])} textures loaded")
        print(f"  [OK] Total: {total} streak textures ready")

    # ----------------------------------------------------------
    def get_random_streak(self, size=None, cv_range=None):
        """
        Return a random streak texture.

        Parameters
        ----------
        size : int or None
            Constrain to a specific pixel width (4/8/16/32).
        cv_range : list of int or None
            Constrain camera-velocity values.

        Returns
        -------
        tex : ndarray float32  (H, W) normalized streak
        cv  : int
        osc : int
        """
        if size is None:
            size = random.choice(list(self.textures.keys()))
        if size not in self.textures:
            size = random.choice(list(self.textures.keys()))

        pool = self.textures[size]
        if cv_range is not None:
            filtered = [t for t in pool if t[1] in cv_range]
            if filtered:
                pool = filtered

        tex_f, cv_val, osc_val = random.choice(pool)
        return tex_f.copy(), cv_val, osc_val


# ================================================================
#  Geometry helpers
# ================================================================

def rotate_streak(streak, angle_deg):
    """Rotate streak texture by angle_deg, expanding the canvas to fit."""
    if abs(angle_deg) < 0.5:
        return streak
    h, w = streak.shape[:2]
    rad = np.radians(abs(angle_deg))
    cos_a, sin_a = abs(np.cos(rad)), abs(np.sin(rad))
    new_w = int(w * cos_a + h * sin_a) + 1
    new_h = int(h * cos_a + w * sin_a) + 1

    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    M[0, 2] += (new_w - w) / 2.0
    M[1, 2] += (new_h - h) / 2.0

    return cv2.warpAffine(streak, M, (new_w, new_h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def scale_streak(streak, height_factor, width_factor=None):
    """
    Scale a streak texture with independent height/width control.
    Rain streaks should be THIN but can be long — so width_factor
    is typically much smaller than height_factor.
    """
    if width_factor is None:
        width_factor = height_factor * 0.35  # default: keep width much smaller
    new_h = max(3, int(streak.shape[0] * height_factor))
    new_w = max(1, int(streak.shape[1] * width_factor))
    # Hard cap: no streak wider than 6 pixels (realistic rain)
    new_w = min(new_w, 6)
    return cv2.resize(streak, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


# ================================================================
#  Compositing
# ================================================================

def make_vertical_taper(h):
    """
    Create a vertical alpha mask that fades at top and bottom.
    Real rain streaks appear/disappear gradually as the drop
    enters and exits the exposure window.
    """
    taper = np.ones(h, dtype=np.float32)
    fade_top = max(2, int(h * 0.15))
    fade_bot = max(2, int(h * 0.20))
    taper[:fade_top] = np.linspace(0.0, 1.0, fade_top)
    taper[-fade_bot:] = np.linspace(1.0, 0.15, fade_bot)  # slight tail at bottom
    return taper.reshape(-1, 1)


def composite_streak(canvas, streak, x, y, intensity, env_local, tint):
    """
    Additively composite one streak onto the float32 canvas
    with vertical taper and per-drop color tint.
    """
    sh, sw = streak.shape[:2]
    ch, cw = canvas.shape[:2]

    # Clip to canvas bounds
    sx1 = max(0, -x)
    sy1 = max(0, -y)
    sx2 = min(sw, cw - x)
    sy2 = min(sh, ch - y)
    if sx1 >= sx2 or sy1 >= sy2:
        return

    cx1, cy1 = x + sx1, y + sy1
    cx2, cy2 = cx1 + (sx2 - sx1), cy1 + (sy2 - sy1)

    region = streak[sy1:sy2, sx1:sx2]

    # Vertical taper (fade at top/bottom of streak)
    taper = make_vertical_taper(sh)[sy1:sy2, :]
    region = region * taper

    # Additive compositing with per-drop tint
    addition = region[:, :, np.newaxis] * (tint * intensity * env_local)
    canvas[cy1:cy2, cx1:cx2] += addition


def build_env_brightness_map(img_float, block=64):
    """
    Build a coarse environmental brightness map.
    This approximates how much light a rain drop would scatter
    at each location (brighter scene → brighter streaks).
    """
    h, w = img_float.shape[:2]
    # Compute luminance
    lum = 0.114 * img_float[:, :, 0] + 0.587 * img_float[:, :, 1] + 0.299 * img_float[:, :, 2]
    # Down-sample to coarse grid, then up-sample (smooth field)
    small = cv2.resize(lum, (w // block + 1, h // block + 1), interpolation=cv2.INTER_AREA)
    env_map = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    # Normalize to [0.4, 1.2] — scene-adaptive but tightly bounded
    env_map = env_map / (np.mean(env_map) + 1e-6)
    env_map = np.clip(env_map, 0.4, 1.2)
    return env_map


# ================================================================
#  Atmospheric effects
# ================================================================

def add_atmospheric_haze(img, visibility, severity):
    """
    Add depth-dependent atmospheric scattering (haze/fog) typical of rain.
    Uses a simple vertical gradient as a depth proxy (top = far, bottom = near).
    """
    h, w = img.shape[:2]

    # Cool blue-gray haze color (BGR)
    haze_color = np.array([0.72, 0.73, 0.78], dtype=np.float32)

    beta = {'light': 0.5, 'medium': 1.0, 'heavy': 1.8}[severity]

    # Vertical depth proxy: row 0 is farthest, row h is nearest
    y_norm = np.linspace(1.0, 0.0, h, dtype=np.float32).reshape(-1, 1, 1)
    # Exponential fog: haze_amount = 1 - exp(-β · depth)
    haze_amount = (1 - np.exp(-beta * y_norm)) * (1 - visibility)
    haze_amount = np.clip(haze_amount, 0, 0.65)

    transmission = 1.0 - haze_amount * 0.7
    haze_layer = haze_color.reshape(1, 1, 3) * haze_amount

    return img * transmission + haze_layer


def add_wet_road_reflection(img, wetness):
    """
    Simulate wet road surface in the lower portion of the image.
    Reflects the scene above with blur and intensity modulation.
    """
    h, w = img.shape[:2]
    road_y = int(h * 0.55)
    road_h = h - road_y
    if road_h < 10:
        return img

    road = img[road_y:, :, :].copy()
    reflection = cv2.flip(road, 0)

    # Anisotropic blur: more horizontal spread (puddle effect)
    kw = max(3, int(15 * wetness)) | 1   # ensure odd
    kh = max(3, int(7 * wetness)) | 1
    reflection = cv2.GaussianBlur(reflection, (kw, kh), 0)

    # Specular boost
    reflection = np.clip(reflection * 1.2, 0, 1)

    # Gradient alpha: stronger near bottom
    alpha = np.linspace(0.02, wetness * 0.35, road_h, dtype=np.float32).reshape(-1, 1, 1)

    img[road_y:, :, :] = img[road_y:, :, :] * (1 - alpha) + reflection * alpha
    return img


def add_subtle_vignette(img, strength=0.15):
    """Darken image edges — mimics lens vignetting in rainy conditions."""
    h, w = img.shape[:2]
    Y, X = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    r_max = np.sqrt(cx ** 2 + cy ** 2)
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / r_max
    mask = 1.0 - strength * (dist ** 2)
    return img * mask[:, :, np.newaxis]


def add_streak_bloom(img_with_rain, img_before_rain, severity):
    """
    Add soft lens bloom/glow around bright rain streaks.
    Real cameras produce a soft halo from light scattered in the lens.
    """
    # Extract just the rain contribution
    rain_layer = np.clip(img_with_rain - img_before_rain, 0, 1)

    # Bloom: large Gaussian blur of the rain-only layer
    bloom_size = {'light': 11, 'medium': 17, 'heavy': 25}[severity]
    bloom_strength = {'light': 0.25, 'medium': 0.35, 'heavy': 0.45}[severity]

    bloom = cv2.GaussianBlur(rain_layer, (bloom_size, bloom_size), 0)
    # Add bloom back (soft glow around streaks)
    return img_with_rain + bloom * bloom_strength


def add_micro_splashes(canvas, h, w, num_splashes, wetness):
    """
    Add tiny bright splash dots in the lower portion of the image
    where raindrops impact surfaces (road, car roofs, etc.).
    """
    if num_splashes <= 0:
        return canvas

    splash_zone_top = int(h * 0.50)  # splashes only in bottom half
    for _ in range(num_splashes):
        sx = random.randint(0, w - 1)
        sy = random.randint(splash_zone_top, h - 1)
        radius = random.choice([1, 1, 1, 2, 2])  # mostly tiny
        brightness = random.uniform(0.02, 0.06) * (1 + wetness)
        # Small bright circle
        cv2.circle(canvas, (sx, sy), radius,
                   (brightness * 0.9, brightness * 0.95, brightness), -1)
    return canvas


# ================================================================
#  Main rain generation pipeline
# ================================================================

def generate_rain_physics(image_path, output_dir, metadata_writer,
                          streak_db, severity='light'):
    """
    Full physics-based rain rendering pipeline.

    Steps:
      1. Load & convert image to float32 [0,1]
      2. Build environment brightness map
      3. Place N rain drop streak textures (additive compositing)
      4. Apply atmospheric haze
      5. Add wet road reflections
      6. Post-processing (darkening, contrast, vignette)
      7. Save JPEG + copy YOLO label + write CSV metadata
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"  [WARN] Could not read: {image_path}")
        return

    img = cv2.resize(img, (1280, 720))
    h, w = img.shape[:2]

    seed = random.randint(0, 99_999_999)
    random.seed(seed)
    np.random.seed(seed)

    img_float = img.astype(np.float32) / 255.0

    # --- Environment brightness map (computed on original scene) ---
    env_map = build_env_brightness_map(img_float)

    # ============================================================
    #  SEVERITY PRESETS
    # ============================================================
    if severity == 'light':
        num_drops    = random.randint(120, 260)
        size_weights = {4: 0.45, 8: 0.35, 16: 0.15, 32: 0.05}
        intensity_range = (0.08, 0.22)
        h_scale_range = (0.25, 0.55)   # height scale
        w_scale_range = (0.08, 0.18)   # width scale
        angle_range  = (-6, 6)
        cv_choices   = [0, 20]
        visibility   = random.uniform(0.82, 0.92)
        wetness      = random.uniform(0.12, 0.30)
        attenuation  = random.uniform(0.88, 0.94)
        score        = random.randint(2, 4)

    elif severity == 'medium':
        num_drops    = random.randint(250, 450)
        size_weights = {4: 0.35, 8: 0.35, 16: 0.20, 32: 0.10}
        intensity_range = (0.06, 0.18)
        h_scale_range = (0.28, 0.65)   # height scale
        w_scale_range = (0.07, 0.16)   # width scale
        angle_range  = (-14, 14)
        cv_choices   = [0, 20, 40]
        visibility   = random.uniform(0.55, 0.75)
        wetness      = random.uniform(0.35, 0.55)
        attenuation  = random.uniform(0.74, 0.86)
        score        = random.randint(5, 7)

    else:  # heavy
        num_drops    = random.randint(300, 550)
        size_weights = {4: 0.30, 8: 0.35, 16: 0.25, 32: 0.10}
        intensity_range = (0.03, 0.09)
        h_scale_range = (0.30, 0.75)   # height scale
        w_scale_range = (0.05, 0.14)   # width scale (still thin!)
        angle_range  = (-18, 18)
        cv_choices   = [0, 20, 40, 60]
        visibility   = random.uniform(0.42, 0.62)
        wetness      = random.uniform(0.50, 0.80)
        attenuation  = random.uniform(0.65, 0.78)
        score        = random.randint(8, 10)

    # ============================================================
    #  STEP 1: ATMOSPHERIC ATTENUATION  (darken scene first)
    #  Rain = overcast sky = less light reaching the scene
    # ============================================================
    img_float *= attenuation

    # ============================================================
    #  STEP 2: PLACE RAIN DROP STREAKS  (depth-layered compositing)
    # ============================================================
    sizes = list(size_weights.keys())
    weights = [size_weights[s] for s in sizes]

    # Coherent wind direction for this frame
    wind_base = random.uniform(angle_range[0] * 0.4, angle_range[1] * 0.4)

    # Save pre-rain image for bloom calculation
    img_before_rain = img_float.copy()

    # --- Depth layers: far drops are faint+thin, near drops are bright+wide ---
    #   layer 0 = far  (top 40%): faint, small, many
    #   layer 1 = mid  (full image): medium
    #   layer 2 = near (bottom 70%): bright, bigger, fewer
    depth_layers = [
        {'frac': 0.45, 'int_mult': 0.5, 'h_mult': 0.6, 'w_mult': 0.7, 'y_range': (0.0, 0.55)},
        {'frac': 0.35, 'int_mult': 1.0, 'h_mult': 1.0, 'w_mult': 1.0, 'y_range': (0.0, 1.0)},
        {'frac': 0.20, 'int_mult': 1.6, 'h_mult': 1.4, 'w_mult': 1.3, 'y_range': (0.25, 1.0)},
    ]

    for layer in depth_layers:
        layer_drops = max(1, int(num_drops * layer['frac']))
        y_lo = int(h * layer['y_range'][0])
        y_hi = int(h * layer['y_range'][1])

        for _ in range(layer_drops):
            # 1. Choose drop size (weighted by severity)
            drop_size = random.choices(sizes, weights=weights, k=1)[0]

            # 2. Get texture
            streak, cv_used, osc_used = streak_db.get_random_streak(
                size=drop_size, cv_range=cv_choices
            )

            # 3. Anisotropic scale with depth adjustment
            hs = random.uniform(*h_scale_range) * layer['h_mult']
            ws = random.uniform(*w_scale_range) * layer['w_mult']
            streak = scale_streak(streak, hs, ws)

            # 4. Rotate (wind + per-drop jitter)
            angle = wind_base + random.gauss(0, 2.5)
            streak = rotate_streak(streak, angle)

            # 5. Position within this depth layer's vertical range
            x = random.randint(-streak.shape[1], w - 1)
            y = random.randint(y_lo - streak.shape[0] // 3, y_hi)

            # 6. Per-drop intensity (depth-adjusted)
            intensity = random.uniform(*intensity_range) * layer['int_mult']

            # 7. Local env brightness
            ey = np.clip(y + streak.shape[0] // 2, 0, h - 1)
            ex = np.clip(x + streak.shape[1] // 2, 0, w - 1)
            env_local = env_map[ey, ex]

            # 8. Per-drop color variation (slight warm/cool shift)
            r_shift = random.gauss(1.0, 0.04)
            tint = np.array([
                0.88 * random.uniform(0.95, 1.05),   # B
                0.93 * random.uniform(0.97, 1.03),   # G
                1.00 * r_shift                        # R
            ], dtype=np.float32)

            # 9. Composite with taper + tint
            composite_streak(img_float, streak, x, y, intensity, env_local, tint)

    # ============================================================
    #  STEP 3: POST-PROCESSING
    # ============================================================

    # Soft-clamp: rain adds light but scene shouldn't blow out
    img_float = np.clip(img_float, 0, 1.0)

    # 0. Lens bloom/glow around bright streaks
    img_float = add_streak_bloom(img_float, img_before_rain, severity)
    img_float = np.clip(img_float, 0, 1.0)

    # 0b. Micro-splashes on ground surfaces
    num_splashes = {'light': random.randint(15, 40),
                    'medium': random.randint(40, 100),
                    'heavy': random.randint(80, 200)}[severity]
    img_float = add_micro_splashes(img_float, h, w, num_splashes, wetness)

    # 1. Atmospheric haze (depth-dependent fog/scattering)
    img_float = add_atmospheric_haze(img_float, visibility, severity)

    # 2. Contrast reduction (scattering washes out contrast)
    mean_lum = np.mean(img_float)
    contrast_loss = 0.06 * (1 - visibility)
    img_float = img_float * (1 - contrast_loss) + mean_lum * contrast_loss

    # 3. Wet road reflections
    img_float = np.clip(img_float, 0, 1)
    img_float = add_wet_road_reflection(img_float, wetness)

    # 4. Subtle vignette
    img_float = add_subtle_vignette(img_float, strength=0.06 + 0.06 * (1 - visibility))

    # 6. Final clamp & convert
    result = np.clip(img_float * 255, 0, 255).astype(np.uint8)

    # ============================================================
    #  SAVE
    # ============================================================
    base_name = os.path.basename(image_path)
    # Handle various extensions
    for ext in ['.jpg.jpg', '.jpeg', '.jpg', '.png', '.bmp']:
        if base_name.lower().endswith(ext):
            stem = base_name[:-len(ext)]
            break
    else:
        stem = os.path.splitext(base_name)[0]

    out_name = f"{stem}_rain_{severity}.jpg"
    out_path = os.path.join(output_dir, out_name)
    cv2.imwrite(out_path, result, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Metadata
    metadata_writer.writerow([
        out_name, 'rain', severity, score,
        num_drops,
        '|'.join(f"{k}px:{v:.0%}" for k, v in size_weights.items()),
        f"h:{h_scale_range[0]:.2f}-{h_scale_range[1]:.2f} w:{w_scale_range[0]:.2f}-{w_scale_range[1]:.2f}",
        f"{angle_range[0]}° to {angle_range[1]}°",
        f"{visibility:.3f}",
        f"{wetness:.3f}",
        f"{np.mean(env_map):.3f}",
        seed
    ])

    # Copy YOLO label
    label_name = f"{stem}.txt"
    src_label = os.path.join('clear_cityscapes_resized', 'labels_fixed', 'train', label_name)
    dst_label = os.path.join(output_dir, f"{stem}_rain_{severity}.txt")
    if os.path.exists(src_label):
        with open(src_label, 'r') as f_in, open(dst_label, 'w') as f_out:
            f_out.write(f_in.read())


# ================================================================
#  ENTRY POINT
# ================================================================

if __name__ == "__main__":
    print("=" * 62)
    print("  Physics-Based Rain Renderer")
    print("  Columbia University Rain Streak DB (Garg & Nayar, TOG 2006)")
    print("=" * 62)

    # --- Load streak database ---
    print("\n[*] Loading rain streak texture database...")
    streak_db = RainStreakDB('rainstreakdb/env_light_database')

    # --- Paths ---
    clear_dir   = 'clear_cityscapes_resized/images/train'
    output_base = 'rainy_physics'
    os.makedirs(output_base, exist_ok=True)

    # --- Gather images ---
    images = sorted([
        f for f in os.listdir(clear_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
    ])

    # ╔═══════════════════════════════════════════════════════╗
    # ║  CHANGE THIS LINE FOR FULL DATASET RUN               ║
    # ║  test:  images[:5]     full:  images[:]               ║
    # ╚═══════════════════════════════════════════════════════╝
    selected = images[:5]

    total = len(selected) * 3  # light + medium + heavy
    print(f"\n[>] Generating {total} rain images "
          f"({len(selected)} source x 3 severities)")
    print(f"   Output -> {os.path.abspath(output_base)}/\n")

    # --- Metadata CSV ---
    meta_path = os.path.join(output_base, 'metadata.csv')
    with open(meta_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            'filename', 'weather', 'severity', 'severity_score',
            'num_drops', 'size_distribution', 'scale_range',
            'angle_range', 'visibility', 'wetness',
            'env_brightness', 'seed'
        ])

        with tqdm(total=total, desc="Rendering", unit="img",
                  bar_format="{l_bar}{bar:30}{r_bar}") as pbar:
            for img_file in selected:
                img_path = os.path.join(clear_dir, img_file)
                for sev in ['light', 'medium', 'heavy']:
                    generate_rain_physics(
                        img_path, output_base, writer, streak_db, sev
                    )
                    pbar.update(1)

    print(f"\n{'-' * 50}")
    print(f"  [OK] {total} rain images saved to  '{output_base}/'")
    print(f"  [OK] Metadata CSV at              '{meta_path}'")
    print(f"  [OK] YOLO labels copied alongside images")
    print(f"{'-' * 50}")
    print(f"\n  To process the FULL dataset ({len(images)} images):")
    print(f"  -> Change  selected = images[:5]  to  selected = images[:]")
    print(f"  -> Re-run the script")
