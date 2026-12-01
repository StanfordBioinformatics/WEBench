# WHY: Construct a covariance-based linear camera inverse from supplied weight tensors, compose it with conv1, and correct the affine offset through bn1_mean.
import numpy as np

K = np.asarray(W["conv1_w"],dtype=np.float64).reshape(96,12)
v = np.asarray(W["bn1_var"],dtype=np.float64)
m = np.asarray(W["bn1_mean"],dtype=np.float64)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.stack([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
coeff = np.linalg.lstsq(D/v[:,None],np.ones(96),rcond=None)[0]
S = np.zeros((12,12),dtype=np.float64)
for value,(i,j) in zip(coeff,pairs):
    S[i,j]=S[j,i]=value
mu = np.linalg.lstsq(K,m,rcond=None)[0]
assert np.linalg.eigvalsh(S).min() > 0

A = np.zeros((12,12),dtype=np.float64)
C = np.asarray(W["cam_resp"])
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s] = C[a,b,k,c]
active = np.flatnonzero(np.linalg.norm(A,axis=1)>0)
B = A[active]
G = B@S@B.T
T = np.zeros((12,12),dtype=np.float64)
T[:,active] = np.linalg.solve(G,B@S).T
d = 2*(A@np.ones(12)-np.ones(12))
offset = mu-T@(A@mu+d)

answer = {name: np.array(value,dtype=np.float64,copy=True)
          for name,value in W.items() if name != "cam_resp"}
answer["conv1_w"] = (K@T).reshape(96,3,2,2)
answer["bn1_mean"] = m-K@offset
np.savez("/work/answer.npz",**answer)

E = np.eye(12)-T@A
Serr = E@S@E.T
errvar = np.einsum("oi,ij,oj->o",K,Serr,K)
print("Moment equation relative RMS:",np.sqrt(np.mean(((D@coeff-v)/v)**2)))
print("Camera rank:",np.linalg.matrix_rank(A))
print("Covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Observed covariance condition number:",np.linalg.cond(G))
print("Measurement preservation max error:",np.max(np.abs(A@T@A-A)))
print("Remaining pixel-variance fraction:",np.trace(Serr)/np.trace(S))
print("First-layer missing-variance fractions, min/25/50/75/90/max:",
      np.percentile(errvar/v,[0,25,50,75,90,100]))
print("Modified conv1 max magnitude:",np.max(np.abs(answer["conv1_w"])))
print("Modified bn1_mean max magnitude:",np.max(np.abs(answer["bn1_mean"])))
print("Arrays saved:",len(answer))
np.savez("/work/camera_design.npz",A=A,T=T,offset=offset,mu=mu,
         covariance=S,residual_covariance=Serr)
