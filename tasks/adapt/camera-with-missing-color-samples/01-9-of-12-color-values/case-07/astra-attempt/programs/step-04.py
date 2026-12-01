# WHY: Construct an affine, moment-based demosaicer entirely from supplied weights,
# absorb it into conv1 and BN1, and verify matrix identities without running a network.
import numpy as np
S=np.load("/work/source_arrays.npz")
K=S["conv1_w"].reshape(96,12)
pairs=[(i,j) for i in range(12) for j in range(i,12)]
A=np.stack([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
coef=np.linalg.lstsq(A,S["bn1_var"],rcond=None)[0]
C=np.zeros((12,12))
for value,(i,j) in zip(coef,pairs):
    C[i,j]=C[j,i]=value
mu=np.linalg.lstsq(K,S["bn1_mean"],rcond=None)[0]
assert np.linalg.eigvalsh(C).min()>0

B=np.zeros((12,12))
R=S["cam_resp"]
for a in range(2):
    for b in range(2):
        site=2*a+b
        for k in range(3):
            for c in range(3):
                B[4*k+site,4*c+site]=R[a,b,k,c]
active=np.flatnonzero(np.any(B!=0,axis=1))
T=B[active]
d=2*(B@np.ones(12)-np.ones(12))

# Standardized camera values z = B x + d.
# Best affine patch estimate: xhat = mu + D (z_active - T mu - d_active).
D=np.linalg.solve(T@C@T.T,T@C).T
Dfull=np.zeros((12,12))
Dfull[:,active]=D
offset=mu-D@(T@mu+d[active])
Knew=K@Dfull

answer={k:np.array(S[k],dtype=np.float64) for k in S.files if k!="cam_resp"}
answer["conv1_w"]=Knew.reshape(96,3,2,2)
answer["bn1_mean"]=S["bn1_mean"]-K@offset
np.savez("/work/answer.npz",**answer)

E=C-D@T@C
E=(E+E.T)/2
relative_error=np.einsum("oi,ij,oj->o",K,E,K)/S["bn1_var"]
print("Full mean moment relative residual:",
      np.linalg.norm(K@mu-S["bn1_mean"])/np.linalg.norm(S["bn1_mean"]))
print("Estimated standardized patch mean:\n",mu.reshape(3,2,2))
print("Observation preservation max error:",np.max(np.abs(T@D-np.eye(9))))
print("Recoverable-subspace first-layer matrix error:",
      np.max(np.abs((Knew@B-K)@C@T.T)))
print("Mean/offset identity error:",
      np.max(np.abs(Knew@(B@mu+d)-answer["bn1_mean"]-(K@mu-S["bn1_mean"]))))
print("Expected lost conv1 variance fraction: mean/median/max",
      relative_error.mean(),np.median(relative_error),relative_error.max())
print("Max new conv1 magnitude:",np.max(np.abs(Knew)))
print("Max new BN1 mean magnitude:",np.max(np.abs(answer["bn1_mean"])))
print("Changed arrays:",
      [k for k in answer if not np.array_equal(answer[k],S[k])])
print("Submitted array count:",len(answer))
np.savez("/work/reconstruction_design.npz",
         covariance=C,mu=mu,camera=B,active=active,D=D,offset=offset)
