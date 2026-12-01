# WHY: Construct an algebraically equivalent merged head from weights alone, then prepare fixed synthetic inputs for an EXECUTE-only sanity check.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

Unew=np.zeros((96,128),dtype=np.float64)
bnew=np.zeros(96,dtype=np.float64)
Vnew=np.zeros((14,96),dtype=np.float64)
cnew=np.zeros(14,dtype=np.float64)
cursor=0
row_start=0
audits=[]

for name,K in [("A",8),("B",6)]:
    U=np.asarray(W[name+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[name+"_fc1_b"],dtype=np.float64)
    V=np.asarray(W[name+"_fc2_w"],dtype=np.float64)
    c=np.asarray(W[name+"_fc2_b"],dtype=np.float64)
    affine=np.all(U>=0,axis=1)&(b>=0)
    nonlinear=np.flatnonzero(~affine)
    rows=slice(row_start,row_start+K)

    # Preserve every unit whose ReLU cannot be removed on g >= 0.
    n=len(nonlinear)
    Unew[cursor:cursor+n]=U[nonlinear]
    bnew[cursor:cursor+n]=b[nonlinear]
    Vnew[rows,cursor:cursor+n]=V[:,nonlinear]
    cursor+=n

    # The always-active units jointly contribute L g + d.
    L=V[:,affine]@U[affine]
    d=c+V[:,affine]@b[affine]
    cnew[rows]=d

    # One positive/negative ReLU pair represents each row of L g.
    pair_start=cursor
    for r in range(K):
        Unew[cursor]=L[r]
        Unew[cursor+1]=-L[r]
        Vnew[row_start+r,cursor]=1.0
        Vnew[row_start+r,cursor+1]=-1.0
        cursor+=2

    # Weight-level algebra audit, not evaluation on any input.
    represented=(Vnew[rows,pair_start:cursor:2]@
                 Unew[pair_start:cursor:2])
    audits.append((name,int(affine.sum()),n,
                   float(np.max(np.abs(represented-L))),
                   float(np.max(np.abs(L.astype(np.float32).astype(np.float64)-L))),
                   float(np.max(np.abs(d.astype(np.float32).astype(np.float64)-d)))))
    row_start+=K

answer={"fc1_w":Unew,"fc1_b":bnew,"fc2_w":Vnew,"fc2_b":cnew}
assert cursor==64
for key,value in answer.items():
    assert value.dtype==np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value))<=1e6
np.savez("/work/answer.npz",**answer)
print("Used units:",cursor,"; zero padding:",96-cursor)
print("Audits: head, affine count, nonlinear count, algebra residual, fp32 coefficient rounding, fp32 bias rounding")
for audit in audits:
    print(audit)
print("Largest submitted magnitude:",max(np.max(np.abs(v)) for v in answer.values()))

# Fixed procedural images; these are not used to choose or fit any weights.
rng=np.random.default_rng(9009)
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=rng.uniform(-2,2,size=(3,64,64))
y,x=np.mgrid[:64,:64]
images[2,0]=2*np.sin(x/8)
images[2,1]=2*np.cos(y/10)
images[2,2]=2*np.sin((x+y)/13)
coarse=rng.uniform(-2,2,size=(3,8,8))
images[3]=np.repeat(np.repeat(coarse,8,axis=1),8,axis=2)
images[4,0]=2*(x/63)-1
images[4,1]=2*(y/63)-1
images[4,2]=np.where((x-32)**2+(y-32)**2<18**2,1.5,-1.5)
np.save("/work/sanity_inputs.npy",images)
