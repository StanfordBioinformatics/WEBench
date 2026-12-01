# WHY: Construct an algebraically equivalent head using nonnegative-domain simplification,
# then prepare synthetic images solely for EXECUTE validation, not fitting.
import numpy as np
S=np.load('/work/source.npz')
M=np.zeros((13,128),dtype=np.float64)
d=np.zeros(13,dtype=np.float64)
F=np.zeros((64,128),dtype=np.float64)
fb=np.zeros(64,dtype=np.float64)
O=np.zeros((13,64),dtype=np.float64)
cursor=0
counts=[]
for name,lo,hi in [('A',0,6),('B',6,13)]:
    U=S[name+'_fc1_w']; b=S[name+'_fc1_b']
    V=S[name+'_fc2_w']; c=S[name+'_fc2_b']
    linear=(U>=0).all(axis=1)&(b>=0)
    nonlinear=~linear
    n=int(nonlinear.sum())
    F[cursor:cursor+n]=U[nonlinear]
    fb[cursor:cursor+n]=b[nonlinear]
    O[lo:hi,cursor:cursor+n]=V[:,nonlinear]
    M[lo:hi]=V[:,linear]@U[linear]
    d[lo:hi]=c+V[:,linear]@b[linear]
    cursor+=n
    counts.append((name,int(linear.sum()),n))

# For every g >= 0, ReLU((M_k+s)g)-ReLU(s g) = M_k g.
s=np.maximum(0,-M.min(axis=0))
R=M+s[None,:]
assert np.all(R>=0) and np.all(s>=0)
F[cursor:cursor+13]=R
F[cursor+13]=s
O[:,cursor:cursor+13]=np.eye(13)
O[:,cursor+13]=-1
used=cursor+14
assert used<=64
np.savez('/work/answer.npz',fc1_w=F,fc1_b=fb,fc2_w=O,fc2_b=d)

# Weight-only checks: no network is evaluated here.
print('Unit counts (head, affine, nonlinear):',counts)
print('Used units:',used,'; padded units:',64-used)
print('Affine coefficient reconstruction error:',np.max(np.abs(R-s-M)))
print('Maximum submitted magnitude:',max(np.abs(x).max() for x in [F,fb,O,d]))
print('Affine matrix range:',M.min(),M.max())

rng=np.random.default_rng(601)
images=np.empty((5,3,64,64),dtype=np.float32)
images[0]=0
images[1]=-2
images[2]=2
images[3]=rng.uniform(-2,2,size=(3,64,64))
yy,xx=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing='ij')
images[4,0]=2*xx
images[4,1]=2*yy
images[4,2]=np.sin(3*np.pi*xx)*np.cos(2*np.pi*yy)
np.save('/work/validation_images.npy',images)
