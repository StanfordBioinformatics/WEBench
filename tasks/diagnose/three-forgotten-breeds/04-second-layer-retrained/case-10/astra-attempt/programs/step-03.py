# WHY: Measure class/conv2 alignment using weight-only path products and spectral statistics.
import numpy as np
from scipy.stats import rankdata
W = np.load("/work/weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=180)
C = W["conv2_w"].reshape(64,-1)
S = {i: W[f"conv{i}_w"].sum(axis=(2,3)) for i in (2,3,5,6)}
P = {i: np.maximum(W[f"conv{i}_w"],0).sum(axis=(2,3)) for i in (2,3,5,6)}
R = np.eye(96)
v = W["conv4_w"].sum(axis=(2,3))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24] += v[g*24:(g+1)*24]
H = W["fc2_w"] - W["fc2_w"].mean(axis=0)
paths = {}
for mode in ["signed","backpos","backcenter","posweight"]:
    d=H.copy()
    mats=[W["fc1_w"],S[6],S[5],R,S[3]]
    if mode=="posweight":
        mats=[np.maximum(W["fc1_w"],0),P[6],P[5],np.maximum(R,0),P[3]]
    for a in mats:
        if mode in ["backpos","backcenter"]:
            d=np.maximum(d,0)
        d=d@a
        if mode=="backcenter":
            d-=d.mean(axis=0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-20
    paths[mode]=d
    e=np.linalg.eigvalsh(C@C.T)
    print("\nMODE",mode)
    for name,X in [
        ("full", C),
        ("dc", S[2]),
        ("ac", (W["conv2_w"]-W["conv2_w"].mean(axis=(2,3),keepdims=True)).reshape(64,-1)),
        ("row-normalized", C/(np.linalg.norm(C,axis=1,keepdims=True)+1e-20)),
    ]:
        norms=np.linalg.norm(d@X,axis=1)
        print(name, np.round(norms,3), "low", np.argsort(norms)[:6])
    print("bias", d@W["conv2_b"])
    print("mean",d@C.mean(axis=1))
    print("channel norm",d@np.linalg.norm(C,axis=1))
    cov=C@C.T
    ev,U=np.linalg.eigh(cov)
    for n in [3,8,16,32]:
        frac=np.sum((d@U[:,:n])**2,axis=1)
        print("bottom-eigenspace",n,np.round(frac,3),"high",np.argsort(-frac)[:6])
print("\nConv2 singular values",np.linalg.svd(C,compute_uv=False))
np.savez("/work/paths.npz", **paths)
