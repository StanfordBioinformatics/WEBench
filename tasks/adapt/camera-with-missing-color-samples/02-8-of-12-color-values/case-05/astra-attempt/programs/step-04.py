# WHY: Construct camera-adapted weights using a covariance model derived only from supplied arrays.
# The only optimization matches weight-derived moment equations; no examples or network evaluations are used.
import numpy as np
from scipy.optimize import minimize_scalar

D=np.load("/work/source_arrays.npz")
M=np.load("/work/moment_model.npz")
T=M["T"]
v=D["bn1_var"]
pairs=[(i,j) for i in range(3) for j in range(i,3)]

# The diagonal spatial-detail covariance is r times the first-difference covariance.
def moment_solution(r):
    U=np.concatenate([T[:,:6],T[:,6:12]+r*T[:,12:18]],axis=1)
    coef=np.linalg.lstsq(U/v[:,None],np.ones(96),rcond=None)[0]
    residual=(U@coef-v)/v
    return np.dot(residual,residual),coef
opt=minimize_scalar(lambda r: moment_solution(r)[0],bounds=(0.001,1.0),
                    method="bounded",options={"xatol":1e-12})
r=float(opt.x)
loss,coef=moment_solution(r)
S=[]
for g in range(2):
    B=np.zeros((3,3))
    for z,(i,j) in zip(coef[6*g:6*(g+1)],pairs):
        B[i,j]=B[j,i]=z
    assert np.linalg.eigvalsh(B).min()>0
    S.append(B)
print("Diagonal/first-difference covariance ratio",r)
print("DC covariance\n",S[0])
print("First-difference covariance\n",S[1])
print("Relative RMS moment residual",np.sqrt(loss/96))

H=M["H"]
Sigma=(np.kron(S[0],np.outer(H[:,0],H[:,0]))
       +np.kron(S[1],np.outer(H[:,1],H[:,1])+np.outer(H[:,2],H[:,2]))
       +np.kron(r*S[1],np.outer(H[:,3],H[:,3])))
mu=np.repeat(M["mu"],4)

# Camera matrix in channel-first 2x2 patch order.
A=np.zeros((12,12))
cam=D["cam_resp"]
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s]=cam[a,b,k,c]
active=np.flatnonzero(np.any(A!=0,axis=1))
C=A[active]
V=C@Sigma@C.T
R=np.linalg.solve(V,C@Sigma).T

# Standardised camera coordinates satisfy z = C*x + d.
d=2*(C@np.ones(12)-np.ones(len(active)))
offset=mu-R@(C@mu+d)
K=D["conv1_w"].reshape(96,12)
Knew=np.zeros((96,12))
Knew[:,active]=K@R

answer={k:np.array(D[k],dtype=np.float64,copy=True)
        for k in D.files if k!="cam_resp"}
answer["conv1_w"]=Knew.reshape(96,3,2,2)
answer["bn1_mean"]=D["bn1_mean"]-K@offset
np.savez("/work/answer.npz",**answer)

# Weight/matrix diagnostics only; these do not evaluate a network on an input.
P=R@C
err_cov=Sigma-R@C@Sigma
prior_var=np.einsum("oi,ij,oj->o",K,Sigma,K)
lost_var=np.einsum("oi,ij,oj->o",K,err_cov,K)
print("Camera consistency residual",np.max(np.abs(C@R-np.eye(len(active)))))
print("Reconstruction projection residual",np.max(np.abs(P@P-P)))
print("Covariance eigenvalue range",np.linalg.eigvalsh(Sigma)[[0,-1]])
print("Modelled conv1 lost-variance fractions, quantiles",
      np.quantile(lost_var/prior_var,[0,.25,.5,.75,.9,1]))
print("Aggregate modelled conv1 lost-variance fraction",lost_var.sum()/prior_var.sum())
print("Maximum new conv1 weight",np.max(np.abs(Knew)))
print("Maximum new BN1 mean",np.max(np.abs(answer["bn1_mean"])))
print("Submitted arrays",len(answer))
np.savez("/work/reconstruction_design.npz",Sigma=Sigma,mu=mu,A=A,
         active=active,R=R,offset=offset,ratio=r)
