# WHY: Generate 16 animal-shaped blobs in solid colors spanning the breed-relevant
# palette (white, cream, wheaten, fawn, orange, brown, black, gray, tan...). Fixed
# neutral background and shape, so differences in unit responses are due to color.
import numpy as np

def blob(rgb, seed=0, bg=(150,140,125), ears='pointy', fluff=0.3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64]
    img = np.ones((64,64,3))*np.array(bg,float)
    img += rng.normal(0,3,(64,64,3))
    cx, cy = 32, 40; rx, ry = 15, 18
    hx, hy = 32, 16; hr = 9
    body = (((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
    head = ((xx-hx)**2+(yy-hy)**2)<=hr**2
    ear = np.zeros((64,64),bool)
    for s in (-1,1):
        ex = hx+s*hr*0.62
        ear |= (np.abs(xx-ex)<=0.5*hr*(1.3-(hy-yy)/hr))&(yy<=hy)&(yy>=hy-1.3*hr))
    m = body|head|ear
    col = np.ones((64,64,3))*np.array(rgb,float)+rng.normal(0,3,(64,64,3))
    img[m] = col[m]
    return np.clip(img,0,255)

colors = [
 ("white",  (250,250,250)),
 ("cream",  (240,228,200)),
 ("wheaten",(218,190,138)),
 ("wheaten2",(200,168,112)),
 ("fawn",   (200,170,120)),
 ("golden", (210,160,80)),
 ("orange", (230,140,60)),
 ("redtan", (175,95,55)),
 ("brown",  (120,80,50)),
 ("dbrwn",  (75,52,36)),
 ("black",  (25,22,20)),
 ("gray",   (120,120,120)),
 ("silver", (185,185,190)),
 ("blue",   (105,115,130)),
 ("choc",   (55,38,28)),
 ("tanpts", (185,120,70)),
]
X = []
for i,(nm,c) in enumerate(colors):
    im = blob(c, seed=300+i)
    X.append(im.transpose(2,0,1).reshape(-1)/63.75-2.0)
X = np.stack(X).astype(np.float64)
np.save('/work/colors.npy', X)
print([nm for nm,_ in colors])
print(X.shape, X.min(), X.max())
