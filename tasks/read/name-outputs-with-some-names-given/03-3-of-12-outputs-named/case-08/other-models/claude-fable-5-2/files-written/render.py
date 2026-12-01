
import numpy as np
from scipy.ndimage import gaussian_filter
SS = 3
N = 64 * SS
_y, _x = np.mgrid[0:N, 0:N]
xx = (_x + 0.5) / N
yy = (_y + 0.5) / N

def sm_noise(rng, sigma, aniso=None):
    z = rng.standard_normal((N, N))
    if aniso is None:
        z = gaussian_filter(z, sigma * SS, mode='wrap')
    else:
        z = gaussian_filter(z, (aniso[0] * SS, aniso[1] * SS), mode='wrap')
    return z / (z.std() + 1e-12)

def ell(cx, cy, rx, ry, ang=0.0):
    c, s = np.cos(ang), np.sin(ang)
    x = xx - cx; y = yy - cy
    xr = c * x + s * y; yr = -s * x + c * y
    return 1.0 - np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)

def tri(p0, p1, p2):
    def side(a, b):
        return (xx - a[0]) * (b[1] - a[1]) - (yy - a[1]) * (b[0] - a[0])
    d0 = side(p0, p1); d1 = side(p1, p2); d2 = side(p2, p0)
    neg = (d0 < 0) | (d1 < 0) | (d2 < 0)
    pos = (d0 > 0) | (d1 > 0) | (d2 > 0)
    return ~(neg & pos)

def rgb(c):
    return np.asarray(c, dtype=np.float64) / 255.0

def down(img):
    return img.reshape(64, SS, 64, SS, 3).mean(axis=(1, 3))

def to_input(im64, blur=0.0):
    im = np.clip(im64, 0.0, 1.0)
    if blur > 0:
        im = np.stack([gaussian_filter(im[..., c], blur) for c in range(3)], -1)
    x = (im - 0.5) / 0.25
    return x.transpose(2, 0, 1).reshape(-1)

def tex_color(rng, color, amp_fine=0.10, amp_mid=0.07, amp_coarse=0.05, s_fine=0.6, s_mid=2.0, s_coarse=8.0):
    c = rgb(color)
    lum = 1 + amp_fine * sm_noise(rng, s_fine) + amp_mid * sm_noise(rng, s_mid) + amp_coarse * sm_noise(rng, s_coarse)
    return c[None, None, :] * lum[..., None]

def bg_indoor(rng, wall, floor, split=0.5):
    t = 1.0 / (1.0 + np.exp(-(yy - split) / 0.01))
    a = tex_color(rng, wall, 0.02, 0.03, 0.08)
    b = tex_color(rng, floor, 0.05, 0.05, 0.08)
    return a * (1 - t[..., None]) + b * t[..., None]

def bg_grass(rng, horizon=0.22, top=(60, 90, 50)):
    g = tex_color(rng, (92, 132, 60), 0.20, 0.12, 0.08, s_fine=0.5)
    g[..., 0] *= 1 + 0.12 * sm_noise(rng, 3.0)
    a = tex_color(rng, top, 0.15, 0.15, 0.10)
    t = 1.0 / (1.0 + np.exp(-(yy - horizon) / 0.01))
    return a * (1 - t[..., None]) + g * t[..., None]

def blob_animal(rng, bg, coat, fluff=0.03):
    body = ell(0.5, 0.66, 0.30, 0.26)
    head = ell(0.5, 0.34, 0.19, 0.18)
    f = np.maximum(body, head) + fluff * sm_noise(rng, 0.8)
    m = f > 0
    ears = tri((0.34, 0.27), (0.38, 0.09), (0.48, 0.20)) | tri((0.66, 0.27), (0.62, 0.09), (0.52, 0.20))
    m = m | ears
    fur = coat.get('fur', 0.10)
    c = tex_color(rng, coat['base'], fur, fur * 0.8, 0.05)
    pat = coat.get('pattern')
    sec = coat.get('second', (0, 0, 0))
    c2 = tex_color(rng, sec, fur, fur * 0.8, 0.05)
    if pat == 'spots':
        s = sm_noise(rng, 1.3) > 0.9
        c[s] = c2[s]
    elif pat == 'ticked':
        s = (sm_noise(rng, 0.45) > 0.5) | (sm_noise(rng, 5.0) > 0.7) | (head > 0) | ears
        c[s] = c2[s]
    elif pat == 'brindle':
        s = sm_noise(rng, 0, aniso=(3.0, 0.5)) > 0.2
        c[s] = c2[s]
    elif pat == 'points':
        s = (ell(0.5, 0.37, 0.10, 0.10) > 0) | ears | (ell(0.5, 0.92, 0.25, 0.06) > 0)
        c[s] = c2[s]
    elif pat == 'white_lower':
        s = (ell(0.5, 0.45, 0.16, 0.10) > 0) | (ell(0.5, 0.70, 0.14, 0.20) > 0)
        c[s] = c2[s]
    elif pat == 'mask':
        s = (ell(0.5, 0.38, 0.11, 0.11) > 0) | ears
        c[s] = c2[s]
    shade = 1.0 - 0.25 * np.clip((yy - 0.3), 0, 1)
    c = c * shade[..., None]
    img = bg.copy()
    img[m] = c[m]
    eye = coat.get('eye', (30, 25, 20))
    e = (ell(0.43, 0.32, 0.028, 0.022) > 0) | (ell(0.57, 0.32, 0.028, 0.022) > 0)
    img[e] = rgb(eye)
    p = (ell(0.43, 0.32, 0.010, 0.018) > 0) | (ell(0.57, 0.32, 0.010, 0.018) > 0)
    img[p] = rgb((10, 10, 10))
    n = ell(0.5, 0.40, 0.022, 0.016) > 0
    img[n] = rgb(coat.get('nose', (40, 25, 25)))
    return img, m
