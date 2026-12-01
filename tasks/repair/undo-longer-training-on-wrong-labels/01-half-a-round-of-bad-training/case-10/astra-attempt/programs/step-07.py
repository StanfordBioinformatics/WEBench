# WHY: Write the specified weight-only drift reversal as rank-at-most-12 factors; no network evaluations or behavioral fitting are used.
import numpy as np
d=np.load("/work/source_head.npz")
A=d["A"]; a=d["a"]; B=d["B"]; b=d["b"]
st=np.load("/work/statistical_drift.npz")
p=st["parameters"]
gate=st["alive"]

# First layer: reverse the saturating, relabelling-correlated row shift
# measured by the weight-statistics model. Use the same shift for its bias.
cat=B[[0,4,7]].mean(0)-B[1]
dog=B[[5,6,11]].mean(0)-B[9]
undo1=p[5]*gate*np.tanh((cat+p[6]*dog+p[7])/p[8])
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=undo1
V1[0,:]=1.0

# Second layer: calibrate the common source-versus-receiver reversal
# from the fitted error offset. Split it slightly toward the sources:
# their gradients were always suppressive, whereas receiver gradients
# could change sign. Small gauge-invariant affinity terms reverse shrinkage.
total_shift=float(p[7]/(1+p[6]))
source_shift=.56*total_shift
receiver_shift=.44*total_shift
centered=B-B.mean(axis=0,keepdims=True)
deltaB=np.zeros_like(B)
deltab=np.zeros_like(b)
for sources,receiver in [([0,4,7],1),([5,6,11],9)]:
    deltaB[sources]=gate[None,:]*(source_shift+.04*centered[sources])
    deltaB[receiver]=-gate*(receiver_shift+.01*centered[sources].sum(axis=0))
    deltab[sources]=.030
    deltab[receiver]=-.024

U2=np.eye(12,dtype=np.float64)
V2=np.concatenate([deltaB,deltab[:,None]],axis=1).astype(np.float64)
answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/answer.npz",**answer)

for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.max(np.abs(x))<=1e6
    print(name,x.shape,"maximum absolute entry",np.max(np.abs(x)))
print("output common shifts:",source_shift,receiver_shift)
print("fc1 inverse row-shift min/mean/max:",undo1.min(),undo1.mean(),undo1.max())
print("edit ranks:",np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("unaffected output rows unchanged:",np.all(V2[[2,3,8,10]]==0))
print("saved /work/answer.npz")
