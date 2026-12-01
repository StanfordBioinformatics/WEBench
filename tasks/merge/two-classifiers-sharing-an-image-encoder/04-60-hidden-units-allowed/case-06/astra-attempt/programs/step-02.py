# WHY: Construct an algebraically equivalent head using retained nonlinear units
# and a shared nonnegative shift to represent all 17 affine output rows.
import numpy as np

fw=np.zeros((60,128),dtype=np.float64)
fb=np.zeros(60,dtype=np.float64)
vw=np.zeros((17,60),dtype=np.float64)
vb=np.zeros(17,dtype=np.float64)
M=np.zeros((17,128),dtype=np.float64)

unit=0
row=0
counts={}
for name,k in [("A",8),("B",9)]:
    w=np.asarray(W[name+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[name+"_fc1_b"],dtype=np.float64)
    v=np.asarray(W[name+"_fc2_w"],dtype=np.float64)
    c=np.asarray(W[name+"_fc2_b"],dtype=np.float64)
    linear=np.all(w>=0,axis=1)&(b>=0)
    nonlinear=np.flatnonzero(~linear)
    n=len(nonlinear)
    fw[unit:unit+n]=w[nonlinear]
    fb[unit:unit+n]=b[nonlinear]
    vw[row:row+k,unit:unit+n]=v[:,nonlinear]
    M[row:row+k]=v[:,linear]@w[linear]
    vb[row:row+k]=c+v[:,linear]@b[linear]
    counts[name]={"linear":int(linear.sum()),"nonlinear":n}
    unit+=n
    row+=k

# For g >= 0, both (M_i+s)g and sg are nonnegative, so
# relu((M_i+s)g) - relu(sg) = M_i g.
shift=np.maximum(0.0,-M.min(axis=0))
fw[unit:unit+17]=M+shift
fw[unit+17]=shift
vw[:,unit:unit+17]=np.eye(17)
vw[:,unit+17]=-1.0

assert unit+18<=60
assert np.all(fw[unit:unit+18]>=0)
residual=vw[:,unit:unit+18]@fw[unit:unit+18]-M
arrays={"fc1_w":fw,"fc1_b":fb,"fc2_w":vw,"fc2_b":vb}
for a in arrays.values():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**arrays)
print("Unit counts:",counts)
print("Used units:",unit+18,"; zero padding:",60-unit-18)
print("Affine coefficient reconstruction max error:",np.max(np.abs(residual)))
print("Maximum submitted magnitude:",max(np.max(np.abs(a)) for a in arrays.values()))

# Fixed synthetic probes for an EXECUTE-only numerical sanity check.
rng=np.random.default_rng(5831)
images=np.empty((4,3,64,64),dtype=np.float32)
images[0]=0.0
images[1]=-2.0
images[2]=2.0
images[3]=rng.uniform(-2.0,2.0,size=(3,64,64))
np.save("/work/probes.npy",images)
