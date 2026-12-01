# WHY: Merge both heads algebraically, retaining every nonlinear unit and
# representing their combined affine maps with always-active ReLU units.
import numpy as np
S=np.load("/work/source_weights.npz")
Unew=np.zeros((60,128),dtype=np.float64)
bnew=np.zeros(60,dtype=np.float64)
Vnew=np.zeros((17,60),dtype=np.float64)
cnew=np.zeros(17,dtype=np.float64)
L=np.zeros((17,128),dtype=np.float64)
unit=0
row=0
for p,k in [("A",8),("B",9)]:
    U=S[p+"_fc1_w"]
    b=S[p+"_fc1_b"]
    V=S[p+"_fc2_w"]
    c=S[p+"_fc2_b"]
    linear=(U.min(axis=1)>=0)&(b>=0)
    nonlinear=np.flatnonzero(~linear)
    n=len(nonlinear)
    Unew[unit:unit+n]=U[nonlinear]
    bnew[unit:unit+n]=b[nonlinear]
    Vnew[row:row+k,unit:unit+n]=V[:,nonlinear]
    L[row:row+k]=V[:,linear]@U[linear]
    cnew[row:row+k]=c+V[:,linear]@b[linear]
    unit+=n
    row+=k
assert unit==35
# For every g >= 0, both (L_i + shift)g and shift*g are nonnegative.
shift=np.maximum(0,-L.min(axis=0))
Unew[35:52]=L+shift[None,:]
Unew[52]=shift
Vnew[:,35:52]=np.eye(17)
Vnew[:,52]=-1
assert Unew[35:53].min()>=0
print("Active slots:",53,"; zero padding slots:",7)
print("Affine coefficient reconstruction error:",
      np.max(np.abs(Vnew[:,35:53]@Unew[35:53]-L)))
arrays=dict(fc1_w=Unew,fc1_b=bnew,fc2_w=Vnew,fc2_b=cnew)
for name,a in arrays.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
    print(name,a.shape,"max magnitude",np.abs(a).max())
np.savez("/work/answer.npz",**arrays)

# Fixed diagnostic images, for EXECUTE only; no fitting or network evaluation here.
rng=np.random.default_rng(412)
images=np.zeros((5,3,64,64),dtype=np.float64)
images[1]=-2
images[2]=2
images[3]=rng.uniform(-2,2,(3,64,64))
axis=np.linspace(-2,2,64)
images[4,0]=axis[None,:]
images[4,1]=axis[:,None]
images[4,2]=(axis[None,:]+axis[:,None])/2
np.save("/work/diagnostic_images.npy",images)
