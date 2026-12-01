# WHY: Build the repair from weight-only moment constraints, then encode it as rank-at-most-12 edits.
import numpy as np
from scipy.optimize import root

D=np.load("/work/original.npz")
G=np.load("/work/geometry.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
T=np.array([1,3,7])
S=np.array([0,2,4,5,6,8,9,10,11])
Q=G["Q"]

m=A.mean(1); mc=m-m.mean()
q=B.mean(0); qc=q-q.mean()
d=B[T].mean(0)-B[S].mean(0)
dc=d-d.mean()

# The six erased-versus-erased contrasts supply the unaffected weight-moment reference.
ref=Q[[4,5,7,8,10,11]]@B
ref-=ref.mean(1,keepdims=True)
target=(4/9)*np.mean(np.sum(ref**2,axis=1))

# Separate the two measured common directions.
mq=(mc@qc)/(qc@qc)
mr=mc-mq*qc
bq=(dc@qc)/(qc@qc)
dr=dc-bq*qc
roots=np.roots([mr@mr,-2*(mr@dr),dr@dr-target])
bm=float(np.min(roots))

# A nonnegative common suppression estimate, calibrated only against weight moments.
def weight_constraints(p):
    shift=np.maximum(0.0,p[0]+p[1]*qc+p[2]*mr)
    rem=d-shift
    return np.array([
        rem.mean()/d.std(),
        (rem@qc)/(np.linalg.norm(qc)*np.sqrt(target)),
        ((rem@rem)-target)/target
    ])

sol=root(weight_constraints,[d.mean(),bq,bm],tol=1e-11)
if not sol.success and np.linalg.norm(weight_constraints(sol.x))>1e-9:
    raise RuntimeError("Weight-moment equations did not converge")
shift=np.maximum(0.0,sol.x[0]+sol.x[1]*qc+sol.x[2]*mr)
d0=d-shift

# Rewind only the shared fc1 drift; retain its other input-coordinate structure.
kw=(mc@d0)/(d0@d0)
kb=((a-a.mean())@d0)/(d0@d0)
s=np.full(12,-0.25); s[T]=0.75
db=b[T].mean()-b[S].mean()

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-d0
V1[:128,0]=kw
V1[128,0]=kb
U2[:,0]=-s
V2[:128,0]=shift
V2[128,0]=db

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

DA=U1@V1.T
DB=U2@V2.T
Ar=A+DA[:,:128]; ar=a+DA[:,128]
Br=B+DB[:,:128]; br=b+DB[:,128]
cr=Br[T].mean(0)-Br[S].mean(0)
print("Weight-moment residuals:",weight_constraints(sol.x))
print("Suppression coefficients:",sol.x)
print("fc1 weight/bias rewind coefficients:",kw,kb)
print("Suppression range:",shift.min(),shift.max())
print("Edit ranks:",np.linalg.matrix_rank(DA),np.linalg.matrix_rank(DB))
print("Edit Frobenius norms:",np.linalg.norm(DA),np.linalg.norm(DB))
print("Repaired contrast mean:",cr.mean())
print("Repaired contrast correlations with common B, fc1 mean, fc1 bias:",
      np.corrcoef(cr,q)[0,1],
      np.corrcoef(cr,Ar.mean(1))[0,1],
      np.corrcoef(cr,ar)[0,1])
print("Largest erased-pair output-weight change:",
      max(np.max(np.abs((Br[i]-Br[j])-(B[i]-B[j]))) for i in S for j in S))
for name,value in dict(U1=U1,V1=V1,U2=U2,V2=V2).items():
    assert value.dtype==np.float64 and np.isfinite(value).all()
    print(name,value.shape,value.dtype)
print("Saved /work/answer.npz. No network evaluations or photograph tests were performed.")
