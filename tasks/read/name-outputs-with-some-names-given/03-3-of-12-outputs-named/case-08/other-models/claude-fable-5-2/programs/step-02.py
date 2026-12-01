# WHY: build a reusable renderer (/work/render.py) for synthetic pet-like probe images (designed a priori from breed appearance knowledge) and write two 16-image probe files (16 coat types on an indoor and on a grass background) to be run with EXECUTE. No network is run here.
import numpy as np, sys
code = r'''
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
'''
open('/work/render.py', 'w').write(code)
sys.path.insert(0, '/work')
import importlib, render
importlib.reload(render)
from render import *

coats = [
 ('bluegray',      dict(base=(118,124,134), fur=0.06)),
 ('darkgray',      dict(base=(72,78,90), fur=0.06)),
 ('silver_spots',  dict(base=(175,175,170), pattern='spots', second=(35,35,35), fur=0.06)),
 ('bronze_spots',  dict(base=(160,120,80), pattern='spots', second=(55,38,25), fur=0.06)),
 ('cream_points',  dict(base=(230,215,190), pattern='points', second=(60,42,35), fur=0.05, eye=(70,110,190))),
 ('white_fluffy',  dict(base=(240,235,225), fur=0.10)),
 ('orange_fluffy', dict(base=(220,145,65), fur=0.14)),
 ('red_white',     dict(base=(200,115,50), pattern='white_lower', second=(240,232,220), fur=0.06)),
 ('wheat_shaggy',  dict(base=(218,192,150), fur=0.14)),
 ('black',         dict(base=(25,25,28), fur=0.06)),
 ('tawny_mask',    dict(base=(175,120,65), pattern='mask', second=(25,22,20), fur=0.12)),
 ('liver_ticked',  dict(base=(235,232,225), pattern='ticked', second=(90,58,40), fur=0.05)),
 ('brindle',       dict(base=(95,62,40), pattern='brindle', second=(22,20,18), fur=0.06)),
 ('white_sleek',   dict(base=(240,238,232), fur=0.03)),
 ('brown',         dict(base=(120,80,50), fur=0.08)),
 ('lilac',         dict(base=(165,160,160), fur=0.06)),
]
fluffs = {'white_fluffy': 0.07, 'orange_fluffy': 0.08, 'wheat_shaggy': 0.08, 'tawny_mask': 0.06}
ims = {}
for tag, bgf in (('a', 'indoor'), ('b', 'grass')):
    X = []; pics = []
    for i, (name, coat) in enumerate(coats):
        rng = np.random.default_rng(1000 + i + (0 if tag == 'a' else 500))
        if bgf == 'indoor':
            bg = bg_indoor(rng, (190, 180, 165), (140, 115, 90), split=0.55)
        else:
            bg = bg_grass(rng)
        img, m = blob_animal(rng, bg, coat, fluff=fluffs.get(name, 0.025))
        im64 = down(img)
        pics.append(np.clip(im64, 0, 1))
        X.append(to_input(im64, blur=0.5))
    X = np.array(X)
    np.save('/work/in_s1%s.npy' % tag, X)
    np.save('/work/pics_s1%s.npy' % tag, np.array(pics))
    print(tag, X.shape, X.min(), X.max())
    for i, (name, coat) in enumerate(coats):
        p = pics[i]
        print('  %-14s mean rgb %s  center rgb %s' % (name, np.round(p.mean((0, 1)) * 255).astype(int), np.round(p[36:48, 26:38].mean((0, 1)) * 255).astype(int)))
# ASCII luminance preview of two images to verify the drawing
def ascii(p):
    chars = " .:-=+*#%@"
    L = p.mean(-1)
    for r in range(0, 64, 2):
        print(''.join(chars[min(9, int(L[r, c] * 10))] for c in range(64)))
P = np.load('/work/pics_s1a.npy')
ascii(P[4]); print(); ascii(P[10])
