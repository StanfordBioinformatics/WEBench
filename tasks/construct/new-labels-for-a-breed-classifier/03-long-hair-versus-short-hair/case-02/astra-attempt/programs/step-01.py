# WHY: Inspect the supplied weights and head geometry to design a weight-only output-layer transformation.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("Names:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))

F = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
A = np.asarray(W["fc1_w"], dtype=np.float64)
c = np.asarray(W["fc1_b"], dtype=np.float64)
long = np.array([2,4,9,10,11,12,13,15,17,19])
short = np.array([0,1,3,5,6,7,8,14,16,18])
y = np.full(20,-1.0); y[long] = 1
Fc = F - F.mean(axis=0)
norm = np.linalg.norm(Fc, axis=1)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 biases:", b)
print("fc2 centered norms:", norm)
print("fc2 centered singular values:", np.linalg.svd(Fc,compute_uv=False))
print("fc1 singular values:", np.linalg.svd(A,compute_uv=False))
print("fc1 bias:", c)
print("head row sums:", F.sum(axis=1))
print("head column norm range:", np.min(np.linalg.norm(Fc,axis=0)), np.max(np.linalg.norm(Fc,axis=0)))
d = y@F/10
print("long-minus-short mean weights:", d)
print("group separation cosines:", (Fc@d)/(norm*np.linalg.norm(d)))
print("centered head Gram:")
print(Fc@Fc.T)
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weight_analysis.npz", F=F,b=b,A=A,c=c,y=y)
