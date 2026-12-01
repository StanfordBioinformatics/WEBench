# WHY: Summarize measured behavior by transformation family and prepare a fixed additional sensitivity bank.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom, gaussian_filter
import json

def outputs(k):
    a = np.load(f"/work/pass_{k}.npz")
    return np.asarray(a["source__outputs"]).reshape(-1,8,8)
z = np.concatenate([outputs(k) for k in range(2,38)],axis=0)
p = softmax(z,axis=-1)
np.save("/work/bank_logits.npy", z)
np.save("/work/bank_probabilities.npy", p)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for name, inds in [
    ("original/flip",np.arange(2)),
    ("original/flip/shifts",np.arange(18)),
    ("crop56",np.arange(18,28)),
    ("crop48",np.arange(28,38)),
    ("crop40",np.arange(38,48)),
    ("appearance",np.arange(48,64)),
    ("rotation",np.arange(64,72)),
    ("original-scale combined",np.r_[0:18,48:72])]:
    q = p[inds].mean(axis=0)
    print(name, "winners",q.argmax(axis=1),"\n",q)

x = np.load("/work/original_photos.npy")
views, descriptions = [], []
def add(y, name):
    views.extend([y.astype(np.float32),y[...,::-1].copy().astype(np.float32)])
    descriptions.extend([name,name+"_flip"])
def resized_padded(h,w):
    y = zoom(x,(1,1,h/64,w/64),order=1,prefilter=False)
    dh,dw=64-h,64-w
    return np.pad(y,((0,0),(0,0),(dh//2,dh-dh//2),(dw//2,dw-dw//2)),mode="reflect")
for size in [60,56,48,40]:
    add(resized_padded(size,size),f"zoomout_{size}")
add(resized_padded(48,64),"vertical_compression")
add(resized_padded(64,48),"horizontal_compression")
rgb=(x+2)/4
for name,gain in [("warm",[1.1,1,0.9]),("cool",[0.9,1,1.1])]:
    add(np.clip(rgb*np.array(gain)[None,:,None,None],0,1)*4-2,name)
for sigma in [0.5,1.0]:
    add(gaussian_filter(x,(0,0,sigma,sigma),mode="reflect"),f"blur_{sigma}")
gray=(rgb*np.array([0.299,0.587,0.114])[None,:,None,None]).sum(axis=1,keepdims=True)
add(np.repeat(gray,3,axis=1)*4-2,"grayscale")
add(gaussian_filter(x,(0,0,2,2),mode="reflect"),"blur_2.0")
views=np.stack(views)
for k in range(len(views)//2):
    np.save(f"/work/extra_{k:02d}.npy",views[2*k:2*k+2].reshape(16,3,64,64))
with open("/work/extra_manifest.json","w") as f:
    json.dump(descriptions,f)
print("Additional fixed bank:",list(enumerate(descriptions)))
