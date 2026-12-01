# WHY: Generate diagnostic inputs (not network activations), and compare already-recorded candidate outputs.
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, maximum_filter, minimum_filter
s = np.load("/work/source_arrays.npz")
x = s["X_cal"]
rng = np.random.default_rng(90210)
center = np.array([3.5, 3.5])
for name, deg, shift, scale in [("gentle", 8, .25, .08), ("affine", 15, .45, .15)]:
    rows = []
    for image in x.reshape(-1,8,8):
        theta = np.deg2rad(rng.uniform(-deg,deg))
        z = rng.uniform(1-scale,1+scale)
        F = z*np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        inv = np.linalg.inv(F)
        translation = rng.uniform(-shift, shift, 2)
        offset = center - inv@(center+translation)
        out = affine_transform(image, inv, offset=offset, output_shape=(8,8),
                               order=1, mode="constant", cval=0, prefilter=False)
        rows.append(np.clip(out,0,1).reshape(-1))
    np.save(f"/work/probe_{name}.npy", np.array(rows))
rows=[]
for i,image in enumerate(x.reshape(-1,8,8)):
    if i%2:
        other=maximum_filter(image,size=2,mode="constant",cval=0)
    else:
        other=minimum_filter(image,size=2,mode="constant",cval=0)
    out=.8*image+.2*other
    noise=gaussian_filter(rng.normal(0,.06,(8,8)),sigma=.55)
    out=np.clip(out+noise*np.sqrt(np.maximum(out,0)),0,1)
    rows.append(out.reshape(-1))
np.save("/work/probe_stroke.npy",np.array(rows))

def rec(no):
    f=np.load(f"/work/pass_{no}.npz")
    return {k.split("__")[-1]:f[k] for k in f.files}
t=rec(1)
mu,l=t["outputs"][:,:8],t["outputs"][:,8:]
rt=np.sum((t["decoded"]-x)**2,axis=1)
for no,name in [(2,"biased_angle"),(3,"spatial"),(4,"decoder"),
                (5,"biased_independent"),(6,"angle"),(7,"coherent")]:
    c=rec(no); mp,lp=c["outputs"][:,:8],c["outputs"][:,8:]
    K=np.sum(np.exp(l-lp)+(mp-mu)**2*np.exp(-lp)-1+lp-l,axis=1)/16
    rp=np.sum((c["decoded"]-x)**2,axis=1)
    print(name, "K mean/max:",K.mean(),K.max(),
          "relative mean-decoded loss:",(rp-rt).mean()/rt.mean())
print("Saved three fixed sets of 16 diagnostic inputs.")
