# WHY: Build 16 textured probes: noise-based textures (ticked/agouti, wavy curls), oriented stripes
# (hound-typick), muzzle-creature, and dilute/grey-blue variants, to separate Pomeranian vs Samoyed
# vs Shiba vs Wheaten vs Pointer, plus cat groups.
import numpy as np
rng = np.random.default_rng(0)

def px(arr):
    x=(np.asarray(arr,dtype=np.float64)/255.0-0.5)/0.25
    return x.transpose(2,0,1).reshape(-1)

def uni(c): return np.tile(np.array(c,dtype=np.float64),(64,64,1))
def gray2rgb(g): return np.dstack([g,g,g])

probes=[]; names=[]
def add(n,img): probes.append(img); names.append(n)

# grey noise textures
add("greynoise_bright", gray2rgb(np.clip(rng.normal(190,45,(64,64)),0,255)))
add("greynoise_dark", gray2rgb(np.clip(rng.normal(70,45,(64,64)),0,255)))
add("greynoise_liver", np.dstack([np.clip(rng.normal(110,45,(64,64)),0,255), np.clip(rng.normal(55,30,(64,64)),0,255), np.clip(rng.normal(40,25,(64,64)),0,255)]))
add("greynoise_cream", np.dstack([np.clip(rng.normal(245,15,(64,64)),0,255), np.clip(rng.normal(220,20,(64,64)),0,255), np.clip(rng.normal(180,25,(64,64)),0,255)]))
# low-freq noise (curls / coarse)
from scipy.ndimage import gaussian_filter
n = gaussian_filter(rng.normal(0,1,(64,64)), 1.5); n/=n.std()
add("curl_lowfreq_bright", gray2rgb(np.clip(200+45*n,0,255)))
n = gaussian_filter(rng.normal(0,1,(64,64)), 2.5); n/=n.std()
add("curl_lowfreq_cream", np.dstack([np.clip(245+12*n,0,255),np.clip(222+18*n,0,255),np.clip(185+25*n,0,255)]))
# stripes: hound-typick (vertical) vs horizontal
img = uni((150,150,150)); img[:, ::6] = (60,60,60); add("vstripes6_fine", img)
img = uni((150,150,150)); img[::6, :] = (60,60,60); add("hstripes6_fine", img)
# diagonal stripes (brindle/Mau tabby)
yy,xx = np.mgrid[0:64,0:64]
img = uni((150,140,130)); img[((yy+xx) % 8) < 3] = (60,45,35); add("diag_stripes", img)
# spots (leopard/mau spotted): dark on grey-brown
img = uni((160,150,140))
mask = rng.random((64,64))>0.93; img[mask]=(50,40,30); add("random_spots", img)
# grey-blue cat colour
add("bluegrey_cat_100_110_125", uni((100,110,125)))
add("bluegrey_cat_140_150_160", uni((160,170,178)))
# pointed cat: cream body, dark face + ears
img = uni((245,235,220)); yy,xx=np.mgrid[0:64,0:64]
face = ((yy-20)**2+(xx-32)**2) <= 12**2
img[face]=(60,45,38)
img[:12, 8:16]=0; img[:12,48:56]=0  # black ears
add("pointed_face_mask", img)
# black-tan saddle: black body, tan head/legs
img = uni((30,25,22)); img[:28,:]=(190,120,55); add("black_tan_head", img)
# liver + white pointer look: liver head patch on white
img = uni((250,250,250)); yy,xx=np.mgrid[0:64,0:64]
m = ((yy-18)**2+(xx-32)**2) <= 11**2
img[m]=(110,55,40); add("pointer_liver_white", img)

X=np.stack([px(p) for p in probes])
np.save('/work/probe2.npy', X)
print(X.shape, np.abs(X).max())
for i,n in enumerate(names): print(i,n)
