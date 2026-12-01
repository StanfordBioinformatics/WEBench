# WHY: Build a DC-preserving inverse and analytically restore high-pass operator norms in a fixed color metric.
# No inputs, activations, logits, or behavioral scores are used.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metric.npz")
G,T,U=m["G"],m["T"],m["U"]
one=np.ones(15)
v=solve(G,one,assume_a="pos")
R=m["R"]-np.outer(v,(one@m["R"]-one))/(one@v)
K=d["conv1_w"].reshape(32,3,15)
dc=K.sum(2,keepdims=True)*np.ones((1,1,15))/15
hp=K-dc
D=dc@R.T
H=hp@R.T
S=.2*np.eye(3)+.8*np.ones((3,3))
def en(A,M,B=None):
    if B is None: B=A
    return np.einsum("oci,cd,ij,odj->o",A,S,M,B,optimize=True)
hp_gain=np.sqrt(en(hp,U)/en(H,G))
raw=D+H
normed=D+hp_gain[:,None,None]*H
print("high-pass norm factors:",np.round(hp_gain,3))
print("total operator norm ratios, DC inverse:",np.round(np.sqrt(en(raw,G)/en(K,U)),3))
print("total operator norm ratios, HP-restored:",np.round(np.sqrt(en(normed,G)/en(K,U)),3))
print("DC max error:",np.max(np.abs(normed.sum(2)-K.sum(2))))
print("corrected weights max magnitude:",np.max(np.abs(normed)))
for tag,Kp in [("dc",raw),("hp_norm",normed)]:
    out={k:d[k].astype(np.float64) for k in d.files if k!="cam_blur"}
    out["conv1_w"]=Kp.reshape(32,3,3,5)
    np.savez("/work/stage1_"+tag+".npz",**out)
np.savez("/work/stage1_design.npz",R=R,hp_gain=hp_gain,S=S)
