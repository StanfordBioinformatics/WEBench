# WHY: Recover a full patch covariance using only algebra on supplied conv1 and BN weights.
import numpy as np
W = dict(np.load("/work/source_weights.npz"))
A = W["conv1_w"].reshape(96,12)
v = W["bn1_var"]
inds = [(i,j) for i in range(12) for j in range(i,12)]
D = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in inds])
weight = 1/v
coef = np.linalg.lstsq(D*weight[:,None],v*weight,rcond=None)[0]
C=np.zeros((12,12))
for (i,j),value in zip(inds,coef):
    C[i,j]=C[j,i]=value
mu = np.linalg.lstsq(A,W["bn1_mean"],rcond=None)[0]
np.set_printoptions(precision=7,suppress=True,linewidth=160)
print("Equation matrix rank:",np.linalg.matrix_rank(D))
print("Equation matrix condition:",np.linalg.cond(D*weight[:,None]))
print("Relative RMS covariance equation residual:",np.sqrt(np.mean(((D@coef-v)/v)**2)))
print("Covariance eigenvalues:",np.linalg.eigvalsh(C))
print("Full covariance:\n",C)
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
for s in range(4):
    E=np.kron(np.eye(3),H[s][:,None])
    print("Mode",s,"color covariance:\n",E.T@C@E)
np.savez("/work/patch_moments.npz",mu=mu,C=C)
