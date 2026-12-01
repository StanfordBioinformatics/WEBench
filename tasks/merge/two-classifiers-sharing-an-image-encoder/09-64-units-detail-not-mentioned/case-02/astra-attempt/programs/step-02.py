# WHY: Construct an algebraically equivalent merged head using nonnegative pooled features;
# fold always-active neurons and encode the resulting signed linear map with a shared offset.
import numpy as np

D=np.load('/work/source_weights.npz')
F=np.zeros((64,128),dtype=np.float64)
b=np.zeros(64,dtype=np.float64)
V=np.zeros((16,64),dtype=np.float64)
c=np.zeros(16,dtype=np.float64)
L=np.zeros((16,128),dtype=np.float64)
cursor=0

for h,offset in [('A',0),('B',8)]:
    U=D[h+'_fc1_w']
    ub=D[h+'_fc1_b']
    O=D[h+'_fc2_w']
    ob=D[h+'_fc2_b']
    linear=(U>=0).all(axis=1)&(ub>=0)
    nonlinear=~linear
    n=int(nonlinear.sum())
    F[cursor:cursor+n]=U[nonlinear]
    b[cursor:cursor+n]=ub[nonlinear]
    V[offset:offset+8,cursor:cursor+n]=O[:,nonlinear]
    L[offset:offset+8]=O[:,linear]@U[linear]
    c[offset:offset+8]=ob+O[:,linear]@ub[linear]
    print(h, 'folded',int(linear.sum()),'retained',n)
    cursor+=n

# For g >= 0, relu((L_i+s)g) - relu(sg) = L_i g.
s=np.maximum(0,-L.min(axis=0))
F[cursor:cursor+16]=L+s[None,:]
F[cursor+16]=s
V[:,cursor:cursor+16]=np.eye(16)
V[:,cursor+16]=-1
assert np.all(F[cursor:cursor+17]>=0)

# Verify the linear factorization using weight matrices only.
reconstructed=V[:,cursor:cursor+17]@F[cursor:cursor+17]
print('Linear weight identity max residual:',np.max(np.abs(reconstructed-L)))
print('Active units:',cursor+17,'zero padding:',64-cursor-17)
print('Largest submitted magnitude:',max(np.max(np.abs(x)) for x in [F,b,V,c]))
np.savez('/work/answer.npz',fc1_w=F,fc1_b=b,fc2_w=V,fc2_b=c)

# Synthetic diagnostic inputs only; no network is evaluated in this code.
rng=np.random.default_rng(2026)
images=np.zeros((5,3,64,64),dtype=np.float64)
images[1]=-2.0
images[2]=2.0
images[3]=rng.uniform(-2,2,size=(3,64,64))
ramp=np.linspace(-2,2,64)
images[4,0]=ramp[None,:]
images[4,1]=ramp[:,None]
images[4,2]=0.5*(ramp[None,:]+ramp[:,None])
np.save('/work/diagnostic_images.npy',images)
