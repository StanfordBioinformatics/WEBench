# WHY: Construct an algebraically exact merged head on g >= 0, using only source weights.
import numpy as np
S=np.load("/work/source_weights.npz")
F=np.zeros((64,128),dtype=np.float64)
b=np.zeros(64,dtype=np.float64)
V=np.zeros((18,64),dtype=np.float64)
c=np.zeros(18,dtype=np.float64)
cursor=0
for block,p in enumerate(("A","B")):
    U=S[p+"_fc1_w"]
    a=S[p+"_fc1_b"]
    T=S[p+"_fc2_w"]
    d=S[p+"_fc2_b"]
    linear=(U.min(axis=1)>=0)&(a>=0)
    nonlinear=~linear
    rows=slice(9*block,9*(block+1))
    n=int(nonlinear.sum())
    cols=slice(cursor,cursor+n)
    F[cols]=U[nonlinear]
    b[cols]=a[nonlinear]
    V[rows,cols]=T[:,nonlinear]
    cursor+=n

    M=T[:,linear]@U[linear]
    affine_bias=d+T[:,linear]@a[linear]
    # Each shifted row and the shared offset are nonnegative.
    # relu((M_i+q)g) - relu(qg) = M_i g for every g >= 0.
    q=np.maximum(0.,-M.min(axis=0))
    P=M+q[None,:]
    assert np.all(P>=0) and np.all(q>=0)
    F[cursor:cursor+9]=P
    F[cursor+9]=q
    V[rows,cursor:cursor+9]=np.eye(9)
    V[rows,cursor+9]=-1.
    c[rows]=affine_bias
    cursor+=10

    residual=P-q[None,:]-M
    rounded=P.astype(np.float32).astype(np.float64)-q.astype(np.float32).astype(np.float64)[None,:]-M
    print(p, "retained nonlinear units:", n)
    print("affine coefficient identity max residual:", np.max(np.abs(residual)))
    print("float32 coefficient-rounding max residual:", np.max(np.abs(rounded)))
    print("affine-bias rounding max residual:",
          np.max(np.abs(affine_bias.astype(np.float32).astype(np.float64)-affine_bias)))

np.savez("/work/answer.npz",fc1_w=F,fc1_b=b,fc2_w=V,fc2_b=c)
print("Used units:",cursor, "; zero-padded:",64-cursor)
for name,z in (("fc1_w",F),("fc1_b",b),("fc2_w",V),("fc2_b",c)):
    print(name,z.shape,z.dtype,"max magnitude",np.max(np.abs(z)))

# Predetermined synthetic images for a numerical check through EXECUTE only.
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=1.0
images[2]=-1.0
grid=np.linspace(-2,2,64,dtype=np.float32)
images[3,0]=grid[None,:]
images[3,1]=grid[:,None]
images[3,2]=(grid[None,:]+grid[:,None])/2
rng=np.random.default_rng(2801)
images[4]=rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
np.save("/work/validation_images.npy",images)
