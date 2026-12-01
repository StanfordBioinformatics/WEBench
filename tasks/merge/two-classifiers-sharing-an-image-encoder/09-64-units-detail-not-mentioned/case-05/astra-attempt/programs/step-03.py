# WHY: Construct an algebraically equivalent merged head using nonnegativity of pooled features.
import numpy as np
D=np.load("/work/source_weights.npz")
F=np.zeros((64,128),dtype=np.float64)
fb=np.zeros(64,dtype=np.float64)
O=np.zeros((17,64),dtype=np.float64)
ob=np.zeros(17,dtype=np.float64)
M=np.zeros((17,128),dtype=np.float64)
cursor=0
for p,start,k in [("A",0,8),("B",8,9)]:
    U=D[p+"_fc1_w"]; b=D[p+"_fc1_b"]
    V=D[p+"_fc2_w"]; c=D[p+"_fc2_b"]
    lin=(U>=0).all(axis=1)&(b>=0)
    idx=np.flatnonzero(~lin)
    n=len(idx)
    F[cursor:cursor+n]=U[idx]
    fb[cursor:cursor+n]=b[idx]
    O[start:start+k,cursor:cursor+n]=V[:,idx]
    M[start:start+k]=V[:,lin]@U[lin]
    ob[start:start+k]=c+V[:,lin]@b[lin]
    print(p, "retained nonlinear units",n,"collapsed linear units",lin.sum())
    cursor+=n

# For all g >= 0, ReLU((M_i+t)g) - ReLU(tg) = M_i g.
t=np.maximum(0,-M.min(axis=0))
F[cursor:cursor+17]=M+t
O[:,cursor:cursor+17]=np.eye(17)
F[cursor+17]=t
O[:,cursor+17]=-1
used=cursor+18
assert used<=64
assert np.min(F[cursor:used])>=0
residual=O[:,cursor:used]@F[cursor:used]-M
print("units used",used,"zero padding units",64-used)
print("affine coefficient identity max residual",np.max(np.abs(residual)))
print("affine coefficient range",M.min(),M.max(),"shared offset max",t.max())
for name,a in [("fc1_w",F),("fc1_b",fb),("fc2_w",O),("fc2_b",ob)]:
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(name,a.shape,"max magnitude",np.max(np.abs(a)))
np.savez("/work/answer.npz",fc1_w=F,fc1_b=fb,fc2_w=O,fc2_b=ob)
np.savez("/work/algebra_certificate.npz",affine_map=M,shared_offset=t,residual=residual)
