# WHY: Generate Pass 1 stimulus battery (16 color & coat-texture probes) and save to /work/pass01.npy for EXECUTE
import numpy as np
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(101)

def to_std(rgb_0_255):
    # rgb_0_255: (H, W, 3) float in [0, 255] -> flattened (3*64*64,) in C,H,W order
    arr = np.clip(rgb_0_255, 0.0, 255.0)
    x = (arr / 255.0 - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1).astype(np.float64)

def solid(r, g, b, noise_std=2.0):
    img = np.zeros((64, 64, 3), dtype=np.float64)
    img[..., 0] = r
    img[..., 1] = g
    img[..., 2] = b
    if noise_std > 0:
        img += rng.normal(0, noise_std, size=img.shape)
    return img

def speckled(base_rgb, spot_rgb, density=0.18, spot_sigma=0.7):
    img = np.zeros((64, 64, 3), dtype=np.float64)
    img[..., :] = base_rgb
    # generate fine speckles
    mask = (rng.random((64, 64)) < density).astype(np.float64)
    mask = gaussian_filter(mask, sigma=spot_sigma)
    mask = np.clip(mask / (mask.max() + 1e-8) * 1.3, 0, 1)
    for c in range(3):
        img[..., c] = base_rgb[c] * (1 - mask) + spot_rgb[c] * mask
    return img

def wavy_fur(base_rgb, dark_rgb, sx=0.8, sy=4.5, contrast=0.7):
    # vertical wavy hair strands
    noise = rng.normal(0, 1, (64, 64))
    fur = gaussian_filter(noise, sigma=(sy, sx))
    fur = (fur - fur.mean()) / (fur.std() + 1e-8)
    w = np.clip(0.5 + 0.25 * contrast * fur, 0, 1)
    img = np.zeros((64, 64, 3), dtype=np.float64)
    for c in range(3):
        img[..., c] = dark_rgb[c] * (1 - w) + base_rgb[c] * w
    return img

def fluffy_fur(base_rgb, hi_rgb, dark_rgb):
    # isotropic medium-high frequency fluff
    n1 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=0.9)
    n2 = gaussian_filter(rng.normal(0, 1, (64, 64)), sigma=2.5)
    f = 0.65 * (n1 / n1.std()) + 0.35 * (n2 / n2.std())
    img = np.zeros((64, 64, 3), dtype=np.float64)
    for c in range(3):
        img[..., c] = base_rgb[c] + np.where(f > 0, (hi_rgb[c] - base_rgb[c]) * np.clip(f/2.5, 0, 1),
                                             (base_rgb[c] - dark_rgb[c]) * np.clip(f/2.5, -1, 0))
    return img

labels = [
    "00_white",
    "01_cream_ivory",
    "02_wheaten_gold",
    "03_orange_foxred",
    "04_mahogany_brown",
    "05_tan_fawn",
    "06_blue_grey",
    "07_seal_darkbrown",
    "08_black",
    "09_grass_green",
    "10_indoor_beige",
    "11_speckled_black_on_white",
    "12_speckled_orange_on_white",
    "13_wavy_white_longfur",
    "14_wavy_wheaten_longfur",
    "15_fluffy_orange_fur",
]

imgs = [
    solid(245, 245, 245),
    solid(240, 225, 195),
    solid(215, 180, 125),
    solid(215, 115, 35),
    solid(125, 55, 25),
    solid(175, 130, 85),
    solid(120, 125, 135),
    solid(60, 40, 25),
    solid(18, 18, 18),
    fluffy_fur((75, 125, 50), (110, 155, 70), (45, 85, 30)),
    solid(165, 135, 105),
    speckled((240, 240, 240), (25, 25, 30), density=0.16, spot_sigma=0.75),
    speckled((242, 238, 230), (195, 110, 45), density=0.16, spot_sigma=0.75),
    wavy_fur((245, 242, 238), (150, 145, 140), sx=0.7, sy=4.5, contrast=0.8),
    wavy_fur((230, 198, 148), (140, 105, 65), sx=0.7, sy=4.5, contrast=0.8),
    fluffy_fur((215, 125, 45), (250, 195, 115), (125, 55, 15)),
]

X = np.stack([to_std(im) for im in imgs], axis=0)
np.save("/work/pass01.npy", X)
print("Saved /work/pass01.npy:", X.shape, X.dtype, "range:", X.min(), X.max())
