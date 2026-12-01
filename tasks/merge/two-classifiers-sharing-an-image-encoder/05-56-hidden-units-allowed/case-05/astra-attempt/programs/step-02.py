# WHY: Construct an algebraically equivalent merged head using nonnegative pooled features, without fitting or evaluating any network.
import numpy as np
D=np.load("/work/source_weights.npz")
names=["A","B"]
K=[8,9]
linear=np.zeros((17,128),dtype=np.float64)
bias=np.zeros(17,dtype=np.float64)
fc1_w=np.zeros((56,128),dtype=np.float64)
fc1_b=np.zeros(56,dtype=np.float64)
fc2_w=np.zeros((17,56),dtype=np.float64)
unit=0
row=0

for name,k in zip(names,K):
    U=D[name+"_fc1_w"]
    b=D[name+"_fc1_b"]
    V=D[name+"_fc2_w"]
    c=D[name+"_fc2_b"]
    active=(U.min(axis=1)>=0)&(b>=0)
    nonlinear=np.flatnonzero(~active)
    n=len(nonlinear)
    fc1_w[unit:unit+n]=U[nonlinear]
    fc1_b[unit:unit+n]=b[nonlinear]
    fc2_w[row:row+k,unit:unit+n]=V[:,nonlinear]
    linear[row:row+k]=V[:,active]@U[active]
    bias[row:row+k]=c+V[:,active]@b[active]
    unit+=n
    row+=k

# For g >= 0, relu((L_j+s)g) - relu(sg) = L_j g.
shift=np.maximum(0.0,-linear.min(axis=0))
start=unit
fc1_w[start:start+17]=linear+shift[None,:]
fc2_w[:,start:start+17]=np.eye(17,dtype=np.float64)
fc1_w[start+17]=shift
fc2_w[:,start+17]=-1.0
fc2_b=bias
used=start+18

# Verify coefficient identities only, not network outputs on any inputs.
reconstructed=fc2_w[:,start:used]@fc1_w[start:used]
print("Nonlinear units:",start)
print("Total used units:",used,"zero padding:",56-used)
print("Affine coefficient identity max error:",np.max(np.abs(reconstructed-linear)))
print("Minimum affine-unit incoming coefficient:",fc1_w[start:used].min())
print("Maximum absolute parameter:",max(np.max(np.abs(a)) for a in [fc1_w,fc1_b,fc2_w,fc2_b]))
assert used<=56
assert np.all(fc1_w[start:used]>=0)
np.savez("/work/answer.npz",fc1_w=fc1_w,fc1_b=fc1_b,fc2_w=fc2_w,fc2_b=fc2_b)

# Prepare four synthetic images for a later EXECUTE-only implementation check.
rng=np.random.default_rng(104)
images=np.zeros((4,3,64,64),dtype=np.float32)
images[1]=rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
axis=np.linspace(-2,2,64,dtype=np.float32)
images[2,0]=axis[None,:]
images[2,1]=axis[:,None]
images[2,2]=(axis[None,:]+axis[:,None])*0.5
images[3]=rng.uniform(-1,1,size=(3,8,8)).repeat(8,axis=1).repeat(8,axis=2)
np.save("/work/synthetic_check.npy",images)
