# WHY: Compare static weight products and filter descriptors; no inputs or network activations are computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = {k: np.asarray(v, dtype=np.float64) for k,v in W.items()}
V = A["fc2_w"] - A["fc2_w"].mean(axis=0, keepdims=True)
H = V @ A["fc1_w"]
def cosine(x):
    return x@x.T / np.maximum(np.outer(np.linalg.norm(x,axis=1),np.linalg.norm(x,axis=1)),1e-20)
print("composed head cosine\n", cosine(H))
print("composed head positive cosine\n", cosine(np.maximum(H,0)))
print("composed head norms", np.linalg.norm(H,axis=1))
B = {}
for l in (2,3,5,6):
    B[l] = A[f"conv{l}_w"].sum(axis=(2,3))
B[4] = np.zeros((96,96))
for g in range(4):
    B[4][24*g:24*(g+1),24*g:24*(g+1)] = A["conv4_w"][24*g:24*(g+1)].sum(axis=(2,3))
B[4] += np.eye(96)
paths={}
for name in ("signed","positive","norm_signed","norm_positive"):
    x=H.copy()
    if "positive" in name:
        x=np.maximum(x,0)
    for l in (6,5,4,3,2):
        b=B[l].copy()
        if "norm" in name:
            b /= np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-15)
        if "positive" in name:
            b=np.maximum(b,0)
        x=x@b
    # Center across units to remove common pathway preferences.
    x -= x.mean(axis=0,keepdims=True)
    x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-15)
    paths[name]=x
    print(name,"conv1 channel pathways\n", x)
K=A["conv1_w"]
dc=K.sum(axis=(2,3))
print("conv1 descriptors: channel, bias, norm, RGB spatial sums, DC fraction, spatial contrast norm")
for k in range(32):
    residual=K[k]-K[k].mean(axis=(1,2),keepdims=True)
    print(k, round(A["conv1_b"][k],3), round(np.linalg.norm(K[k]),3),
          np.round(dc[k],3),
          round(np.linalg.norm(dc[k])/np.sqrt(15)/np.linalg.norm(K[k]),3),
          round(np.linalg.norm(residual),3))
print("static pathway-weighted RGB filter sums")
for name,x in paths.items():
    print(name,"\n",x@dc)
np.savez("/work/weight_analysis.npz", H=H, dc=dc, **paths)
