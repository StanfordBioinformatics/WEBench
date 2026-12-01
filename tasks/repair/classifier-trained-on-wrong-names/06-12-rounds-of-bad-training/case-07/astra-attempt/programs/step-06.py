# WHY: Construct the stated weight-only repair and factor it into the required rank-12 submission.
import numpy as np
z=np.load("/work/original.npz")
A=np.column_stack([z["fc1_w"],z["fc1_b"]]).astype(np.float64)
B=np.column_stack([z["fc2_w"],z["fc2_b"]]).astype(np.float64)
S=np.array([1,2,3,4,5,6,7,8,11])
T=np.array([0,9,10])

# Remove the differential common component of suppressed and surviving labels.
Br=B.copy()
Br[S]-=B[S].mean(axis=0)
Br[T]-=B[T].mean(axis=0)

# Remove class-dependent remnants along the large, shared suppression direction.
n=B[S].mean(axis=0)
n/=np.linalg.norm(n)
Br-=np.outer(Br@n,n)

# Identify the shared surviving-label direction outside repaired class contrasts.
X=Br[:,:128]
m=B[T,:128].mean(axis=0)
q=m-np.linalg.pinv(X,rcond=1e-10)@(X@m)
q/=np.linalg.norm(q)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=q
V1[:,0]=-0.75*(A.T@q)
U2=np.eye(12,dtype=np.float64)
V2=(Br-B).T.copy()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

Ar=A+U1@V1.T
print("tensor shapes/dtypes",[(k,v.shape,str(v.dtype)) for k,v in dict(U1=U1,V1=V1,U2=U2,V2=V2).items()])
print("submitted numbers",sum(v.size for v in [U1,V1,U2,V2]))
print("edit ranks",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("edit Frobenius norms",np.linalg.norm(Ar-A),np.linalg.norm(Br-B))
print("linear weight-product preservation error",np.linalg.norm(X@(Ar-A)))
print("output cohort-mean residuals",np.linalg.norm(Br[S].mean(0)),np.linalg.norm(Br[T].mean(0)))
print("all finite",all(np.isfinite(v).all() for v in [U1,V1,U2,V2]))
print("factor reconstruction error",np.linalg.norm(B+U2@V2.T-Br))
