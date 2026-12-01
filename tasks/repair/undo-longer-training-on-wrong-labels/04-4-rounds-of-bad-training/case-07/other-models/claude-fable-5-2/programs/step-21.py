# WHY: Build a second set of 16 synthetic probe drawings (8 unaffected-breed-like: black, grey-blue, grey-round, hairless; 8 group-like: wheat/white/small shaggy dogs, pointed/fluffy cats) for EXECUTE sanity checks of candidates against the source network. Inputs only; no network is run here.
import numpy as np, json
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(777)
Hh=Ww=64
yy, xx = np.mgrid[0:Hh, 0:Ww].astype(float)
def pink(beta=1.0):
    fy = np.fft.fftfreq(Hh)[:,None]; fx = np.fft.fftfreq(Ww)[None,:]
    f = np.sqrt(fx**2+fy**2); f[0,0] = 1.0
    spec = (rng.normal(size=(Hh,Ww)) + 1j*rng.normal(size=(Hh,Ww)))/f**beta
    spec[0,0] = 0
    im = np.real(np.fft.ifft2(spec)); return (im-im.mean())/im.std()
def ell(cx, cy, rx, ry): return (((xx-cx)/rx)**2 + ((yy-cy)/ry)**2) <= 1.0
def tri(cx, cy, w, hgt): return (yy <= cy) & (yy >= cy-hgt) & (np.abs(xx-cx) <= w*(yy-(cy-hgt))/hgt)
def soft(m, s=1.0): return gaussian_filter(m.astype(float), s)
def background(col, var=0.08):
    img = np.zeros((3,Hh,Ww)); lum = pink(1.5)*var
    for c in range(3): img[c] = col[c] + lum + pink(1.2)*var*0.4
    return img
def animal(bg, fur, tex=0.08, fluffy=1.0, ears='cat', point=None, eye=(0.2,0.2,0.1), size=1.0, nose=(0.15,0.1,0.1), wrinkle=False, cxo=0, cyo=0, bodyw=1.0, patch=None, muzzle=None):
    img = background(bg)
    cx = 32 + cxo + rng.uniform(-2,2); cy = 30 + cyo + rng.uniform(-2,2)
    hr = 15*size
    body = ell(cx+rng.uniform(-3,3), cy+26*size, 20*size*bodyw, 22*size)
    head = ell(cx, cy, hr, hr*0.92)
    if ears == 'cat':
        e1 = tri(cx-hr*0.6, cy-hr*0.55, hr*0.38, hr*0.75); e2 = tri(cx+hr*0.6, cy-hr*0.55, hr*0.38, hr*0.75)
    elif ears == 'bigcat':
        e1 = tri(cx-hr*0.7, cy-hr*0.45, hr*0.5, hr*1.1); e2 = tri(cx+hr*0.7, cy-hr*0.45, hr*0.5, hr*1.1)
    elif ears == 'smallcat':
        e1 = tri(cx-hr*0.65, cy-hr*0.7, hr*0.28, hr*0.45); e2 = tri(cx+hr*0.65, cy-hr*0.7, hr*0.28, hr*0.45)
    else:
        e1 = ell(cx-hr*0.95, cy+hr*0.1, hr*0.33, hr*0.7); e2 = ell(cx+hr*0.95, cy+hr*0.1, hr*0.33, hr*0.7)
    m = body | head | e1 | e2
    ms = soft(m, 0.8 + 1.5*fluffy)
    if fluffy > 0.5: ms = np.clip(ms + 0.25*fluffy*pink(0.3)*(ms>0.05)*(ms<0.95), 0, 1)
    ftex = gaussian_filter(rng.normal(size=(Hh,Ww)), 0.7)*tex*2 + pink(1.0)*tex
    furimg = np.zeros((3,Hh,Ww))
    for c in range(3): furimg[c] = fur[c] + ftex
    if patch is not None:
        pm = soft(pink(1.8) > 0.2, 2.0)
        for c in range(3): furimg[c] = furimg[c]*(1-pm) + (patch[c]+ftex)*pm
    if point is not None:
        pm = soft(ell(cx, cy+hr*0.15, hr*0.55, hr*0.6) | e1 | e2, 2.0)
        for c in range(3): furimg[c] = furimg[c]*(1-pm) + (point[c] + ftex*0.5)*pm
    if muzzle is not None:
        mm = soft(ell(cx, cy+hr*0.35, hr*0.45, hr*0.38), 1.5)
        for c in range(3): furimg[c] = furimg[c]*(1-mm) + (muzzle[c] + ftex*0.5)*mm
    if wrinkle:
        wr = np.sin(yy*1.3 + 2*pink(1.5))*0.04
        for c in range(3): furimg[c] += wr
    for c in range(3): img[c] = img[c]*(1-ms) + furimg[c]*ms
    for sx in (-1, 1):
        em = soft(ell(cx+sx*hr*0.4, cy-hr*0.1, hr*0.16, hr*0.13), 0.6)
        pu = soft(ell(cx+sx*hr*0.4, cy-hr*0.1, hr*0.06, hr*0.11), 0.4)
        for c in range(3):
            img[c] = img[c]*(1-em) + eye[c]*em
            img[c] = img[c]*(1-pu) + 0.03*pu
    nm = soft(ell(cx, cy+hr*0.3, hr*0.13, hr*0.1), 0.6)
    for c in range(3): img[c] = img[c]*(1-nm) + nose[c]*nm
    return np.clip(img, 0, 1)
green=(0.35,0.5,0.3); beige=(0.72,0.63,0.52); greyb=(0.55,0.55,0.57); blueb=(0.45,0.55,0.7); brownb=(0.45,0.35,0.28); redb=(0.55,0.25,0.22); darkb=(0.25,0.22,0.2); whiteb=(0.85,0.84,0.8)
P=[]; desc=[]
def add(img, dsc): P.append(img); desc.append(dsc)
# unaffected-like
add(animal(greyb, (0.05,0.05,0.06), tex=0.02, fluffy=0.2, eye=(0.85,0.6,0.1)), 'black cat on grey (Bombay)')
add(animal(green, (0.07,0.06,0.06), tex=0.02, fluffy=0.3, eye=(0.8,0.7,0.2), size=1.15), 'black cat on grass (Bombay)')
add(animal(whiteb, (0.42,0.46,0.54), tex=0.03, fluffy=0.2, eye=(0.25,0.65,0.3), size=0.95, bodyw=0.8), 'slim grey-blue cat green eyes on white (RusBlue)')
add(animal(brownb, (0.40,0.45,0.53), tex=0.03, fluffy=0.2, eye=(0.3,0.7,0.35)), 'grey-blue cat green eyes on brown (RusBlue)')
add(animal(beige, (0.52,0.54,0.6), tex=0.05, fluffy=0.6, ears='smallcat', eye=(0.85,0.5,0.1), size=1.2, bodyw=1.2), 'chubby grey cat small ears copper eyes (BritSH)')
add(animal(redb, (0.5,0.52,0.57), tex=0.05, fluffy=0.6, ears='smallcat', eye=(0.9,0.55,0.1), size=1.25, bodyw=1.2), 'chubby grey cat on red (BritSH)')
add(animal(redb, (0.82,0.66,0.6), tex=0.012, fluffy=0.0, ears='bigcat', eye=(0.5,0.7,0.6), wrinkle=True, bodyw=0.75), 'pink hairless big ears on red (Sphynx)')
add(animal(darkb, (0.7,0.6,0.58), tex=0.012, fluffy=0.0, ears='bigcat', eye=(0.6,0.75,0.4), wrinkle=True, size=1.1, bodyw=0.7), 'grey-pink hairless on dark (Sphynx)')
# group-like
add(animal(green, (0.82,0.68,0.45), tex=0.11, fluffy=1.1, ears='dog', eye=(0.1,0.07,0.05), size=1.05), 'wheat shaggy dog on grass (Wheaten)')
add(animal(beige, (0.78,0.62,0.4), tex=0.12, fluffy=1.2, ears='dog', eye=(0.1,0.07,0.05), muzzle=(0.55,0.42,0.3)), 'wheat shaggy dog indoors (Wheaten)')
add(animal(blueb, (0.96,0.96,0.95), tex=0.07, fluffy=1.4, ears='cat', eye=(0.08,0.06,0.05), size=1.2, nose=(0.05,0.05,0.05)), 'white fluffy pointed-ear dog on blue (Samoyed)')
add(animal(green, (0.92,0.91,0.87), tex=0.06, fluffy=1.0, ears='dog', eye=(0.12,0.08,0.05), size=1.3, bodyw=1.2, nose=(0.05,0.05,0.05)), 'big white floppy-ear dog on grass (GrPyr)')
add(animal(brownb, (0.85,0.8,0.7), tex=0.1, fluffy=1.2, ears='dog', eye=(0.06,0.05,0.05), size=0.85, patch=(0.2,0.17,0.15)), 'small cream/black shaggy dog (Havanese)')
add(animal(beige, (0.85,0.55,0.3), tex=0.1, fluffy=1.4, ears='smallcat', eye=(0.85,0.55,0.1), size=1.25, bodyw=1.3), 'orange fluffy round cat small ears (Persian)')
add(animal(blueb, (0.92,0.9,0.84), tex=0.09, fluffy=1.2, point=(0.4,0.32,0.28), eye=(0.25,0.45,0.9), size=1.15, bodyw=1.2), 'fluffy cream cat dark points blue eyes (Birman/Ragdoll)')
add(animal(brownb, (0.9,0.84,0.72), tex=0.02, fluffy=0.0, point=(0.18,0.13,0.1), eye=(0.25,0.45,0.95), size=0.95, bodyw=0.75, ears='bigcat'), 'slim cream shorthair dark points blue eyes (Siamese)')
P = np.stack(P); X = ((P-0.5)/0.25).reshape(len(P), -1)
np.save('/work/probes2a.npy', X[:8]); np.save('/work/probes2b.npy', X[8:])
json.dump(desc, open('/work/probes2_desc.json','w'))
print(X.shape, X.min(), X.max())
for i,dsc in enumerate(desc): print(i, dsc)
