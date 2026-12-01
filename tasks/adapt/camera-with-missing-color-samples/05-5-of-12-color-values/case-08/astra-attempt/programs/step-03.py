# WHY: Derive a camera inverse analytically from recovered weight-only moments,
# and fold its affine offset into bn1_mean. No network is run.
import numpy as np
D=np.load("/work/source_arrays.npz")
S=np.load("/work/moment_analysis.npz")
A=D["conv1_w"].reshape(96,12)
mu=S["mu_full"]
C=S["cov_full"]
M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                M[k*4+a*2+b,c*4+a*2+b]=D["cam_resp"][a,b,k,c]
active=np.flatnonzero(np.any(M!=0,axis=1))
T=M[active]
offset=2*(T@np.ones(12)-np.ones(len(active)))
L=np.linalg.solve(T@C@T.T,T@C).T
R=np.zeros((12,12))
R[:,active]=L
bias=mu-L@(offset+T@mu)
C_est=L@T@C
C_err=C-C_est
var_full=np.einsum("oi,ij,oj->o",A,C,A)
var_est=np.einsum("oi,ij,oj->o",A,C_est,A)
retained=var_est/var_full
print("Active input coordinates:",active)
print("Camera covariance condition:",np.linalg.cond(T@C@T.T))
print("Residual covariance eigenvalues:",np.linalg.eigvalsh(C_err))
print("Pixel variance retained:",np.diag(C_est)/np.diag(C))
print("Conv1 variance retained quantiles:",np.quantile(retained,[0,.1,.25,.5,.75,.9,1]))
print("Mean retained:",retained.mean())
U=S["U"]
for i,name in enumerate(["DC","horizontal","vertical","diagonal"]):
    P=np.kron(np.eye(3),U[:,i:i+1].T)
    print(name,"source/residual covariance:\n",P@C@P.T,"\n",P@C_err@P.T)
print("Constant-color gain:\n",np.kron(np.eye(3),np.ones((1,4))/4)@L@T@np.kron(np.eye(3),np.ones((4,1))))
N={k:D[k].copy() for k in D.files if k!="cam_resp"}
N["conv1_w"]=(A@R).reshape(96,3,2,2)
N["bn1_mean"]=D["bn1_mean"]-A@bias
np.savez("/work/lmmse.npz",**N)
np.savez("/work/reconstruction.npz", M=M,T=T,active=active,L=L,R=R,bias=bias,
         mu=mu,C=C,C_est=C_est,C_err=C_err,var_full=var_full,var_est=var_est)
