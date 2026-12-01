# WHY: Invert tensor moment equations from conv1 and stored bn1 statistics;
# no images, network outputs, or hidden activations are computed.
import numpy as np
S = np.load("/work/source_weights.npz")
F = S["conv1_w"].reshape(96,12)
v = S["bn1_var"]
m = S["bn1_mean"]
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float).T/2
# Columns of H are DC, horizontal, vertical, and diagonal spatial modes.
U = np.einsum("ocs,sm->ocm", F.reshape(96,3,4), H)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
D = np.column_stack([U[:,i,k]*U[:,j,k]*(1 if i==j else 2)
                     for k in range(4) for i,j in pairs])
theta,_,_,_ = np.linalg.lstsq(D,v,rcond=None)
modes = np.zeros((4,3,3))
for k in range(4):
    for z,(i,j) in enumerate(pairs):
        modes[k,i,j] = modes[k,j,i] = theta[6*k+z]
print("Stationary moment map condition number:",np.linalg.cond(D))
print("Variance tensor residual RMSE:", np.sqrt(np.mean((D@theta-v)**2)))
print("Relative residual norm:", np.linalg.norm(D@theta-v)/np.linalg.norm(v))
np.set_printoptions(precision=7,suppress=True)
for k,label in enumerate(["DC","horizontal","vertical","diagonal"]):
    print(label,"covariance:\n",modes[k])
    print("eigenvalues:",np.linalg.eigvalsh(modes[k]))
M = F.reshape(96,3,4).sum(axis=2)
mu = np.linalg.lstsq(M,m,rcond=None)[0]
print("Inferred standardized colour means:",mu)
print("Mean tensor residual RMSE:",np.sqrt(np.mean((M@mu-m)**2)))
# Inspect the unrestricted weight-only moment inversion for consistency.
pairs12=[(i,j) for i in range(12) for j in range(i,12)]
Dfull=np.column_stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs12])
tf=np.linalg.lstsq(Dfull,v,rcond=None)[0]
cf=np.zeros((12,12))
for z,(i,j) in enumerate(pairs12):
    cf[i,j]=cf[j,i]=tf[z]
print("Unrestricted covariance eigenvalues:",np.linalg.eigvalsh(cf))
print("Unrestricted moment residual RMSE:",np.sqrt(np.mean((Dfull@tf-v)**2)))
np.savez("/work/moment_analysis.npz",H=H,U=U,D=D,theta=theta,modes=modes,mu=mu)
