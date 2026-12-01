# WHY: Construct an algebraically equivalent head on g>=0, using only weight transformations.
import numpy as np
D=np.load("/work/source_weights.npz")
F=np.zeros((64,128),dtype=np.float64)
b=np.zeros(64,dtype=np.float64)
O=np.zeros((14,64),dtype=np.float64)
d=np.zeros(14,dtype=np.float64)
L=np.zeros((14,128),dtype=np.float64)
cursor=0
for hi,name in enumerate(["A","B"]):
    X=D[name+"_fc1_w"]; xb=D[name+"_fc1_b"]; Y=D[name+"_fc2_w"]
    active=np.all(X>=0,axis=1)&(xb>=0)
    inactive=np.all(X<=0,axis=1)&(xb<=0)
    keep=np.flatnonzero(~(active|inactive))
    rows=slice(7*hi,7*(hi+1))
    cols=slice(cursor,cursor+len(keep))
    F[cols]=X[keep]
    b[cols]=xb[keep]
    O[rows,cols]=Y[:,keep]
    L[rows]=Y[:,active]@X[active]
    d[rows]=D[name+"_fc2_b"]+Y[:,active]@xb[active]
    cursor+=len(keep)
nonlinear_count=cursor
for r in range(14):
    F[cursor]=np.maximum(L[r],0)
    F[cursor+1]=np.maximum(-L[r],0)
    O[r,cursor]=1
    O[r,cursor+1]=-1
    cursor+=2
assert cursor==63
assert np.all(F[nonlinear_count:]>=0)
residual=np.max(np.abs(O[:,nonlinear_count:]@F[nonlinear_count:]-L))
print("Weight-only affine reconstruction residual:",residual)
print("Retained nonlinear units:",nonlinear_count,"linear units:",cursor-nonlinear_count,"zero padding:",64-cursor)
np.savez("/work/answer.npz",fc1_w=F,fc1_b=b,fc2_w=O,fc2_b=d)
for k,a in dict(fc1_w=F,fc1_b=b,fc2_w=O,fc2_b=d).items():
    print(k,a.shape,a.dtype,"max absolute value",np.max(np.abs(a)))

# Fixed synthetic inputs for numerical validation through EXECUTE only.
rng=np.random.default_rng(2026)
images=np.zeros((5,3,64,64),dtype=np.float64)
images[1]=-2
images[2]=2
images[3]=rng.uniform(-2,2,(3,64,64))
axis=np.linspace(-2,2,64)
images[4,0]=axis[None,:]
images[4,1]=axis[:,None]
images[4,2]=(axis[None,:]+axis[:,None])/2
np.save("/work/validation_images.npy",images)
