# WHY: Construct an algebraically equivalent merged head using g >= 0, without fitting or running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

Unew=np.zeros((64,128),dtype=np.float64)
bnew=np.zeros(64,dtype=np.float64)
Vnew=np.zeros((13,64),dtype=np.float64)
cnew=np.zeros(13,dtype=np.float64)
linear=[]
offset=0
out_offset=0
records=[]

for name,K in [("A",6),("B",7)]:
    U=np.asarray(W[name+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[name+"_fc1_b"],dtype=np.float64)
    V=np.asarray(W[name+"_fc2_w"],dtype=np.float64)
    c=np.asarray(W[name+"_fc2_b"],dtype=np.float64)
    active=np.all(U>=0,axis=1)&(b>=0)
    remaining=np.flatnonzero(~active)
    n=len(remaining)
    rows=slice(out_offset,out_offset+K)
    cols=slice(offset,offset+n)
    Unew[cols]=U[remaining]
    bnew[cols]=b[remaining]
    Vnew[rows,cols]=V[:,remaining]
    L=V[:,active]@U[active]
    linear.append(L)
    cnew[rows]=c+V[:,active]@b[active]
    records.append((name,int(active.sum()),n,remaining.tolist()))
    offset+=n
    out_offset+=K

L=np.vstack(linear)
# Every row L_j+s and the helper s are nonnegative.
# Thus ReLU((L_j+s)g)-ReLU(sg)=L_j g whenever g>=0.
s=np.maximum(0.0,-L.min(axis=0))
start=offset
Unew[start:start+13]=L+s[None,:]
Unew[start+13]=s
Vnew[:,start:start+13]=np.eye(13)
Vnew[:,start+13]=-1.0

assert offset==39
assert np.all(Unew[start:start+14]>=0)
assert np.max(np.abs(Vnew[:,start:start+14]@Unew[start:start+14]-L))<1e-12
arrays=dict(fc1_w=Unew,fc1_b=bnew,fc2_w=Vnew,fc2_b=cnew)
for a in arrays.values():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
np.savez("/work/answer.npz",**arrays)
print("source partitions:",records)
print("used units:",start+14,"zero padding:",64-(start+14))
print("affine coefficient reconstruction residual:",
      np.max(np.abs(Vnew[:,start:start+14]@Unew[start:start+14]-L)))
print("float32 coefficient reconstruction residual:",
      np.max(np.abs(Vnew[:,start:start+14].astype(np.float32).astype(np.float64)
                    @Unew[start:start+14].astype(np.float32).astype(np.float64)-L)))
print("maximum submitted magnitude:",max(np.abs(a).max() for a in arrays.values()))

# Fixed synthetic inputs for an EXECUTE-only numerical sanity check.
rng=np.random.default_rng(621)
images=np.zeros((4,3,64,64),dtype=np.float64)
images[1]=rng.uniform(-2,2,size=(3,64,64))
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images[2]=np.stack([2*xx,2*yy,xx+yy])
checker=((np.indices((64,64)).sum(axis=0)//4)%2)*4-2
images[3]=np.stack([checker,-checker,checker])
np.save("/work/sanity_inputs.npy",images)
