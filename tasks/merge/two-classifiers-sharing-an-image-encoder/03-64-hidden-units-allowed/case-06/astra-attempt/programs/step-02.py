# WHY: Construct an algebraically equivalent merged head using weight products only;
# verify its coefficients and prepare synthetic inputs solely for numerical testing.
import numpy as np
S=np.load("/work/source_weights.npz")
Unew=np.zeros((64,128),dtype=np.float64)
bnew=np.zeros(64,dtype=np.float64)
Vnew=np.zeros((17,64),dtype=np.float64)
cnew=np.zeros(17,dtype=np.float64)
L=np.zeros((17,128),dtype=np.float64)
cursor=0
for name,lo,hi in [("A",0,8),("B",8,17)]:
    U=S[name+"_fc1_w"]; b=S[name+"_fc1_b"]
    V=S[name+"_fc2_w"]; c=S[name+"_fc2_b"]
    linear=(U.min(axis=1)>=0)&(b>=0)
    nonlinear=np.flatnonzero(~linear)
    n=len(nonlinear)
    Unew[cursor:cursor+n]=U[nonlinear]
    bnew[cursor:cursor+n]=b[nonlinear]
    Vnew[lo:hi,cursor:cursor+n]=V[:,nonlinear]
    assert np.array_equal(Unew[cursor:cursor+n],U[nonlinear])
    assert np.array_equal(bnew[cursor:cursor+n],b[nonlinear])
    L[lo:hi]=V[:,linear]@U[linear]
    cnew[lo:hi]=c+V[:,linear]@b[linear]
    cursor+=n

linear_start=cursor
offset=np.maximum(0,-L.min(axis=0))
Unew[cursor:cursor+17]=L+offset[None,:]
Vnew[:,cursor:cursor+17]=np.eye(17)
cursor+=17
Unew[cursor]=offset
Vnew[:,cursor]=-1
cursor+=1
assert cursor==53
assert Unew[linear_start:cursor].min()>=0
residual=Vnew[:,linear_start:cursor]@Unew[linear_start:cursor]-L
print("Units: nonlinear",linear_start,"linear implementation",cursor-linear_start,
      "unused",64-cursor)
print("Maximum algebraic coefficient residual:",np.max(np.abs(residual)))
L32=Vnew[:,linear_start:cursor].astype(np.float32).astype(np.float64) @ Unew[linear_start:cursor].astype(np.float32).astype(np.float64)
print("Maximum coefficient residual after float32 weight conversion:",np.max(np.abs(L32-L)))
print("Maximum submitted magnitude:",max(np.max(np.abs(a)) for a in [Unew,bnew,Vnew,cnew]))
np.savez("/work/answer.npz",fc1_w=Unew,fc1_b=bnew,fc2_w=Vnew,fc2_b=cnew)

# Inputs are generated independently of all head outputs and are not used for fitting.
rng=np.random.default_rng(2026)
y,x=np.mgrid[-1:1:64j,-1:1:64j]
images=np.zeros((10,3,64,64),dtype=np.float32)
images[1]=-2
images[2]=2
images[3]=np.stack([2*x,2*y,x-y])
images[4]=rng.uniform(-2,2,size=(3,64,64))
for i in range(5,10):
    for c in range(3):
        z=np.zeros((64,64))
        for j in range(1,7):
            z += rng.normal()*np.sin(np.pi*(rng.uniform(-3,3)*x+rng.uniform(-3,3)*y)+rng.uniform(-np.pi,np.pi))/j
        images[i,c]=2*np.tanh(z)
np.save("/work/numeric_test_1.npy",images[:5])
np.save("/work/numeric_test_2.npy",images[5:])
