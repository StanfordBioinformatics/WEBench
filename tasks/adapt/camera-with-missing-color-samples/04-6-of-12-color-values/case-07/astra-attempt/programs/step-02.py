# WHY: Recover candidate input moments from convolution weights and stored BN
# parameters only. These are weight-only equations, not evaluations on images.
import numpy as np
Z = np.load("/work/source_arrays.npz")
C = Z["conv1_w"].reshape(96,12)
v = Z["bn1_var"]
m = Z["bn1_mean"]
H = np.array([[1,1,1,1],[1,-1,1,-1],
              [1,1,-1,-1],[1,-1,-1,1]],float)/2
T = np.kron(np.eye(3),H.T)
D = (C @ T).reshape(96,3,4)
mu3 = np.linalg.lstsq(C.reshape(96,3,4).sum(2),m,rcond=None)[0]
mu12 = np.linalg.lstsq(C,m,rcond=None)[0]
print("Stationary mean, standardised:",mu3)
print("Unrestricted means:\n",mu12.reshape(3,4))
print("Mean residual rms, stationary/unrestricted:",
      np.sqrt(np.mean((C@np.repeat(mu3,4)-m)**2)),
      np.sqrt(np.mean((C@mu12-m)**2)))

bases=[]
labels=[]
for mode in range(4):
    for i in range(3):
        for j in range(i,3):
            B=np.zeros((12,12))
            B[i*4+mode,j*4+mode]=1
            B[j*4+mode,i*4+mode]=1
            bases.append(T@B@T.T)
            labels.append((mode,i,j))
bases=np.array(bases)
A=np.einsum("oi,kij,oj->ok",C,bases,C)
for power in [0,.5,1]:
    scale=v**(-power)
    sol=np.linalg.lstsq(A*scale[:,None],v*scale,rcond=None)[0]
    S=np.einsum("k,kij->ij",sol,bases)
    Sm=T.T@S@T
    pred=np.einsum("oi,ij,oj->o",C,S,C)
    print("\nVariance weighting power",power,
          "relative rms",np.sqrt(np.mean(((pred-v)/v)**2)),
          "absolute rms",np.sqrt(np.mean((pred-v)**2)))
    for mode in range(4):
        B=Sm[mode::4,mode::4]
        print("mode",mode,"covariance\n",B,"eigenvalues",np.linalg.eigvalsh(B))
    print("Spatial single-pixel covariance:\n",S[::4,::4])
    np.savez(f"/work/moment_fit_{power}.npz",cov=S,mu=np.repeat(mu3,4),
             basis=bases,coeff=sol)
# Unrestricted moment inversion is diagnostic of the statistical uncertainty.
pairs=[(i,j) for i in range(12) for j in range(i,12)]
Af=np.column_stack([C[:,i]*C[:,j]*(1 if i==j else 2) for i,j in pairs])
coef=np.linalg.lstsq(Af/v[:,None],np.ones(96),rcond=None)[0]
Sf=np.zeros((12,12))
for (i,j),q in zip(pairs,coef):
    Sf[i,j]=Sf[j,i]=q
print("\nUnrestricted covariance eigenvalues",np.linalg.eigvalsh(Sf))
print("Unrestricted relative residual",
      np.sqrt(np.mean(((np.einsum("oi,ij,oj->o",C,Sf,C)-v)/v)**2)))
print("Moment system condition numbers, structured and unrestricted:",
      np.linalg.cond(A/v[:,None]),np.linalg.cond(Af/v[:,None]))
