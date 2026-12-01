# WHY: Summarize executed crop results and construct a fixed, non-optimized sensitivity panel.
import numpy as np
from scipy.ndimage import shift, gaussian_filter, rotate
from scipy.special import softmax
np.set_printoptions(precision=3, suppress=True, linewidth=140)

for name,passes in [("48-pixel crops",range(12,21)),("40-pixel crops",range(21,26))]:
    P=np.stack([softmax(np.load(f"/work/pass_{p}.npz")["source__outputs"],axis=-1).reshape(2,8,8)
                for p in passes])
    print(name, "mean probabilities:\n", P.mean(axis=(0,1)))

x=np.load("/work/original_photos.npy")
p=np.clip(x/4+0.5,0,1)
views=[]
for dy in (-4,0,4):
    for dx in (-4,0,4):
        if dy or dx:
            y=np.stack([shift(im,(0,dy,dx),order=0,mode="reflect",prefilter=False) for im in x])
            views.append((f"shift_{dy}_{dx}",y))
for delta in (-0.075,0.075):
    views.append((f"brightness_{delta}",4*(np.clip(p+delta,0,1)-0.5)))
for factor in (0.8,1.2):
    views.append((f"contrast_{factor}",np.clip(factor*x,-2,2)))
for gamma in (0.8,1.25):
    views.append((f"gamma_{gamma}",4*(p**gamma-0.5)))
lum=np.sum(p*np.array([0.299,0.587,0.114])[None,:,None,None],axis=1,keepdims=True)
for sat in (0.5,1.5):
    views.append((f"saturation_{sat}",4*(np.clip(lum+sat*(p-lum),0,1)-0.5)))
for sigma in (0.5,1.0,1.5):
    views.append((f"blur_{sigma}",gaussian_filter(x,(0,0,sigma,sigma),mode="reflect")))
smooth=gaussian_filter(x,(0,0,1,1),mode="reflect")
for amount in (0.5,1.0):
    views.append((f"unsharp_{amount}",np.clip(x+amount*(x-smooth),-2,2)))
for angle in (-15,-8,8,15):
    views.append((f"rotate_{angle}",rotate(x,angle,axes=(2,3),reshape=False,order=1,mode="reflect",prefilter=False)))
assert len(views)==25
for k,(name,y) in enumerate(views):
    batch=np.concatenate([y,y[:,:,:,::-1]],axis=0).astype(np.float32)
    np.save(f"/work/panel_{k:02d}.npy",batch)
np.save("/work/panel_names.npy",np.array([name for name,y in views]))
print("Panel:",list(enumerate([name for name,y in views])))
