# WHY: Summarize existing EXECUTE results, compare weight-only head geometry,
# and prepare a fixed final panel of photo transformations.
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
from pathlib import Path

def p_from_pass(i):
    z = np.load(f"/work/pass_{i}.npz")["source__outputs"].astype(np.float64)
    e = np.exp(z-z.max(-1,keepdims=True))
    return (e/e.sum(-1,keepdims=True)).reshape(2,8,8)

for name, ids in [("shifts",range(17,25)), ("lighting",range(25,33)),
                  ("full-frame combined",[1,*range(17,33)])]:
    avg = np.stack([p_from_pass(i) for i in ids]).mean((0,1))
    print(name, "\n", np.round(avg,3), "\nTop:", avg.argmax(1))

A = np.asarray(W["fc2_w"])
B = np.asarray(W["fc1_w"])
for name, M in [("fc2 centered", A-A.mean(0)),
                ("fc2 times fc1", A@B)]:
    G = M@M.T
    C = G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    print(name, "cosines:\n",np.round(C,3))

photos = np.load("/work/photos.npy")
pix = photos/4+0.5
dest = Path("/work/final_views")
dest.mkdir(exist_ok=True)
names = []
def save(name, arr):
    arr = np.clip(np.asarray(arr,dtype=np.float32),-2,2)
    batch = np.concatenate([arr,arr[:,:,:,::-1]]).copy()
    np.save(str(dest/(name+".npy")),batch)
    names.append(name)

def affine_batch(matrix):
    center = np.array([31.5,31.5])
    offset = center-matrix@center
    return np.stack([np.stack([
        affine_transform(ch,matrix,offset=offset,output_shape=(64,64),
                         order=1,mode="reflect",prefilter=False) for ch in x])
                     for x in photos])

for angle in [-10,10,-20,20]:
    t=np.deg2rad(angle)
    M=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    save(f"rotate_{angle}",affine_batch(M))
for scale in [0.875,0.75]:
    save(f"zoomout_{scale}",affine_batch(np.eye(2)/scale))
for sy,sx in [(1,1.15),(1,1/1.15),(1.15,1),(1/1.15,1)]:
    save(f"aspect_{sy:.3f}_{sx:.3f}",affine_batch(np.diag([1/sy,1/sx])))
for sigma in [0.5,0.9]:
    save(f"blur_{sigma}",gaussian_filter(photos,sigma=(0,0,sigma,sigma),mode="reflect"))
for name,gains in [("warm",[1.08,1,0.92]),("cool",[0.92,1,1.08])]:
    save(name,(np.clip(pix*np.array(gains)[None,:,None,None],0,1)-0.5)*4)
for gamma in [0.6,1.6]:
    save(f"gamma_{gamma}",(np.clip(pix,0,1)**gamma-0.5)*4)
rng=np.random.default_rng(72451)
for std in [0.015,0.03]:
    save(f"noise_{std}",(np.clip(pix+rng.normal(0,std,pix.shape),0,1)-0.5)*4)
np.save("/work/final_view_names.npy",np.array(names))
print("Final fixed panel:")
for name in names:
    print("/work/final_views/"+name+".npy")
