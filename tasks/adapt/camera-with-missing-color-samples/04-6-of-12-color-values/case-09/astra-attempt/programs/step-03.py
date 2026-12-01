# WHY: Recover local second moments from supplied conv1 and BN1 arrays only; no network is run.
import numpy as np
S = np.load("/work/source_arrays.npz")
F = S["conv1_w"].reshape(96,12)
v = S["bn1_var"]
m = S["bn1_mean"]
mu, *_ = np.linalg.lstsq(F,m,rcond=None)
print("inferred standardized patch mean:\n", mu.reshape(3,2,2))
print("mean-equation relative residual", np.linalg.norm(F@mu-m)/np.linalg.norm(m))
pairs = [(i,j) for i in range(12) for j in range(i,12)]
A = np.stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
z, *_ = np.linalg.lstsq(A,v,rcond=None)
C = np.zeros((12,12))
for (i,j),t in zip(pairs,z):
    C[i,j] = C[j,i] = t
print("full covariance-equation condition", np.linalg.cond(A))
print("full covariance relative residual",np.linalg.norm(A@z-v)/np.linalg.norm(v))
print("full covariance eigenvalues",np.linalg.eigvalsh(C))
print("full covariance diagonal",np.diag(C).reshape(3,4))
H = np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])/2
T = np.kron(np.eye(3),H)
Cm = T@C@T.T
print("mode color-covariance blocks:")
for q in range(4):
    inds = np.arange(3)*4+q
    print(q, Cm[np.ix_(inds,inds)])
bases = []
names = []
for q in range(4):
    for i in range(3):
        for j in range(i,3):
            B = np.zeros((12,12))
            B[i*4+q,j*4+q]=B[j*4+q,i*4+q]=1
            bases.append(T.T@B@T)
            names.append((q,i,j))
bases=np.array(bases)
D=np.einsum("oi,kij,oj->ok",F,bases,F)
u,*_=np.linalg.lstsq(D,v,rcond=None)
Cs=np.einsum("k,kij->ij",u,bases)
print("reflection-symmetric relative residual",np.linalg.norm(D@u-v)/np.linalg.norm(v))
print("structured covariance eigenvalues",np.linalg.eigvalsh(Cs))
print("structured mode blocks:")
for q in range(4):
    inds=np.arange(3)*4+q
    print(q,(T@Cs@T.T)[np.ix_(inds,inds)])
np.savez("/work/patch_moments.npz",mu=mu,C_full=C,C_struct=Cs,T=T,
         bases=bases,D=D,u=u,mean_residual=m-F@mu,var_residual=v-D@u)
