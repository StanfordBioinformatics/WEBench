# WHY: Recover a full local covariance from weight-only moment equations and
# quantify the analytic conditional projection; no input or network is evaluated.
import numpy as np
D = np.load("/work/source_arrays.npz")
K = D["conv1_w"].reshape(96,12)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
B = np.zeros((len(pairs),12,12))
for b,(i,j) in enumerate(pairs):
    B[b,i,j] = B[b,j,i] = 1
Aeq = np.einsum("oi,kij,oj->ok",K,B,K)
sv = np.linalg.svd(Aeq,compute_uv=False)
coef = np.linalg.lstsq(Aeq,D["bn1_var"],rcond=None)[0]
C = np.einsum("k,kij->ij",coef,B)
mu = np.linalg.lstsq(K,D["bn1_mean"],rcond=None)[0]
print("moment matrix condition number:",sv[0]/sv[-1])
print("full covariance relative residual:",
      np.linalg.norm(Aeq@coef-D["bn1_var"])/np.linalg.norm(D["bn1_var"]))
print("covariance eigenvalues:",np.linalg.eigvalsh(C))
print("pixel colour covariance:\n", np.array([[np.mean([C[c*4+s,d*4+s] for s in range(4)])
                                                  for d in range(3)] for c in range(3)]))
R=D["cam_resp"]
M=np.zeros((4,12))
for s in range(4):
    a,b=divmod(s,2)
    M[s,np.arange(3)*4+s]=R[a,b,0]
S=M@C@M.T
L=np.linalg.solve(S,M@C).T
Cp=L@S@L.T
E=C-Cp
v0=np.einsum("oi,ij,oj->o",K,C,K)
vp=np.einsum("oi,ij,oj->o",K,Cp,K)
print("retained first-conv variance quantiles:",
      np.percentile(vp/v0,[0,5,10,25,50,75,90,95,100]))
print("retained per-colour variance:",
      [np.trace(Cp[c*4:(c+1)*4,c*4:(c+1)*4])/np.trace(C[c*4:(c+1)*4,c*4:(c+1)*4])
       for c in range(3)])
print("reconstruction L (RGB x 4 sites x 4 measurements):\n",L.reshape(3,4,4))
# BN-normalized filter-space uncertainty (a weight-only statistic).
scale=D["bn1_g"]/np.sqrt(D["bn1_var"]+1e-5)
Cb=(scale[:,None]*K)@E@(scale[:,None]*K).T
print("normalized posterior variance mean:",np.trace(Cb)/96)
print("dominant uncertainty eigenvalues:",np.linalg.eigvalsh(Cb)[-8:])
np.savez("/work/full_moments.npz",C=C,mu=mu,M=M,L=L,Cp=Cp,E=E,v0=v0,vp=vp)
