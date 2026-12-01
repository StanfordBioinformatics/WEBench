# WHY: Construct the analytic 52-unit merge, without fitting to any network behavior.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
fw=np.zeros((52,128),dtype=np.float64)
fb=np.zeros(52,dtype=np.float64)
ow=np.zeros((17,52),dtype=np.float64)
ob=np.zeros(17,dtype=np.float64)
offsets=[]
cursor=0
parts=[]

for s, start, k in [("A",0,8),("B",8,9)]:
    F=np.asarray(W[s+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[s+"_fc1_b"],dtype=np.float64)
    V=np.asarray(W[s+"_fc2_w"],dtype=np.float64)
    d=np.asarray(W[s+"_fc2_b"],dtype=np.float64)
    linear=(F>=0).all(axis=1)&(b>=0)
    nonlinear=~linear
    idx=np.flatnonzero(nonlinear)
    n=len(idx)
    fw[cursor:cursor+n]=F[idx]
    fb[cursor:cursor+n]=b[idx]
    ow[start:start+k,cursor:cursor+n]=V[:,idx]
    cursor+=n

    M=V[:,linear]@F[linear]
    c=d+V[:,linear]@b[linear]
    # For every g >= 0, relu((M_j - shift)g) = (M_j - shift)g.
    # The resulting logits equal source logits minus shift@g for all rows.
    shift=M.min(axis=0)
    P=M-shift[None,:]
    assert np.all(P>=0)
    parts.append((s,start,k,P,c))
    offsets.append(shift)
    print(s, "nonlinear units", n, "linear units collapsed", int(linear.sum()),
          "collapsed weight range", (float(P.min()),float(P.max())))

assert cursor==35
for s,start,k,P,c in parts:
    fw[cursor:cursor+k]=P
    ow[start+np.arange(k),cursor+np.arange(k)]=1.0
    ob[start:start+k]=c
    cursor+=k
assert cursor==52

answer=dict(fc1_w=fw,fc1_b=fb,fc2_w=ow,fc2_b=ob)
for name,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.abs(a).max()<=1e6
    print(name,a.shape,"maximum magnitude",float(np.abs(a).max()))
np.savez("/work/answer.npz",**answer)
np.savez("/work/merge_certificate.npz",A_shift=offsets[0],B_shift=offsets[1])

# Fixed synthetic probes for a subsequent EXECUTE-only numerical check.
rng=np.random.default_rng(174)
t=np.linspace(-2,2,64,dtype=np.float32)
yy,xx=np.meshgrid(t,t,indexing="ij")
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=1.0
images[2]=rng.uniform(-2,2,size=(3,64,64))
images[3]=np.stack([xx,yy,(xx+yy)/2])
images[4]=np.stack([np.sin(3*xx),np.cos(4*yy),np.sin(2*(xx+yy))])*2
np.save("/work/probes.npy",images)
print("Saved analytic merge and five fixed synthetic probes.")
