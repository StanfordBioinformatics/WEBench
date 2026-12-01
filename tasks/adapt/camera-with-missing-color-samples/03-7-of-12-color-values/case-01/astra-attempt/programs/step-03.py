# WHY: Construct a weight-only, covariance-based inverse of the camera and
# algebraically fold it into conv1 and bn1. Measure only matrix identities
# and the covariance of information that the camera loses.
import numpy as np
S=dict(np.load("/work/source_arrays.npz"))
K=S["conv1_w"].reshape(96,12)
m=S["bn1_mean"]
v=S["bn1_var"]
mu=np.linalg.lstsq(K,m,rcond=None)[0]
basis=[]
for i in range(12):
    for j in range(i,12):
        b=np.zeros((12,12))
        if i==j:
            b[i,j]=1.
        else:
            b[i,j]=b[j,i]=1/np.sqrt(2)
        basis.append(b)
basis=np.array(basis)
Q=np.einsum("ni,kij,nj->nk",K,basis,K)
coef=np.linalg.lstsq(Q/v[:,None],np.ones(96),rcond=None)[0]
C=np.einsum("k,kij->ij",coef,basis)

# Ordering within a cell is C,(row,column), consistent with conv1.
A=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s]=S["cam_resp"][a,b,k,c]
active=np.flatnonzero(np.linalg.norm(A,axis=1)>0)
Ar=A[active]
P=np.zeros((12,12))
P[:,active]=np.linalg.solve(Ar@C@Ar.T,Ar@C).T
d=2*(A@np.ones(12)-np.ones(12))
offset=mu-P@(d+A@mu)
Knew=K@P
bconv=K@offset
N={name:np.array(value,dtype=np.float64,copy=True)
   for name,value in S.items() if name!="cam_resp"}
N["conv1_w"]=Knew.reshape(96,3,2,2)
N["bn1_mean"]=m-bconv
np.savez("/work/answer.npz",**N)
np.savez("/work/camera_design.npz",
         A=A,P=P,d=d,offset=offset,mu=mu,cov=C)

E=np.eye(12)-P@A
Cerr=E@C@E.T
res=np.einsum("ni,ij,nj->n",K,Cerr,K)
ratios=res/v
print("Camera rank:",np.linalg.matrix_rank(A))
print("Camera-consistency max error:",np.max(np.abs(A@P@A-A)))
print("Projection idempotence max error:",np.max(np.abs((P@A)@(P@A)-P@A)))
print("Recovered covariance eigenvalues:",np.linalg.eigvalsh(C))
print("Lost input variance / total:",np.trace(Cerr)/np.trace(C))
print("Conv1 lost-variance fractions [min,25%,50%,75%,90%,max]:",
      np.quantile(ratios,[0,.25,.5,.75,.9,1]))
print("Average conv1 lost-variance fraction:",ratios.mean())
print("Folded conv1 maximum magnitude:",np.max(np.abs(Knew)))
print("Folded bn1_mean range:",N["bn1_mean"].min(),N["bn1_mean"].max())
print("Saved",len(N),"arrays to /work/answer.npz")
