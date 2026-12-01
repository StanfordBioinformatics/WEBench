# WHY: Recover local moment estimates from supplied conv1 weights and BN statistics only; no inputs or network evaluations.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=160)
A=np.asarray(W["conv1_w"]).reshape(96,12)
m=np.asarray(W["bn1_mean"])
v=np.asarray(W["bn1_var"])
mu12=np.linalg.lstsq(A,m,rcond=None)[0]
B=A.reshape(96,3,4).sum(axis=2)
mu3=np.linalg.lstsq(B,m,rcond=None)[0]
print("mean12",mu12.reshape(3,4),"common mean",mu3)
print("mean residual rms (full/common)",np.sqrt(np.mean((A@mu12-m)**2)),np.sqrt(np.mean((B@mu3-m)**2)))

ij=[(i,j) for i in range(12) for j in range(i,12)]
D=np.stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in ij],axis=1)
theta=np.linalg.lstsq(D/v[:,None],np.ones(96),rcond=None)[0]
Cfull=np.zeros((12,12))
for t,(i,j) in zip(theta,ij):
    Cfull[i,j]=Cfull[j,i]=t
print("full covariance eigenvalues",np.linalg.eigvalsh(Cfull))
print("full relative residual rms",np.sqrt(np.mean(((D@theta-v)/v)**2)))

H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
F=np.einsum("ocs,ms->omc",A.reshape(96,3,4),H)
pairs=[(i,j) for i in range(3) for j in range(i,3)]
def recover(groups,tag):
    basis=[]
    for group in groups:
        for i,j in pairs:
            basis.append(sum(F[:,s,i]*F[:,s,j]*(1 if i==j else 2) for s in group))
    Dm=np.stack(basis,axis=1)
    par=np.linalg.lstsq(Dm/v[:,None],np.ones(96),rcond=None)[0]
    modes=np.zeros((4,3,3))
    for k,group in enumerate(groups):
        mat=np.zeros((3,3))
        for t,(i,j) in zip(par[6*k:6*k+6],pairs):
            mat[i,j]=mat[j,i]=t
        for s in group:
            modes[s]=mat
    pred=Dm@par
    print(tag,"relative residual rms",np.sqrt(np.mean(((pred-v)/v)**2)))
    print(tag,"mode covariances",modes)
    print(tag,"mode eigenvalues",np.linalg.eigvalsh(modes))
    C=np.einsum("mcd,ms,mt->csdt",modes,H,H).reshape(12,12)
    return modes,C,pred
modes4,C4,pred4=recover([[0],[1],[2],[3]],"reflection symmetry")
modes3,C3,pred3=recover([[0],[1,2],[3]],"square symmetry")
np.savez("/work/moment_analysis.npz",mu12=mu12,mu3=mu3,Cfull=Cfull,C4=C4,C3=C3,modes4=modes4,modes3=modes3,H=H)
print("source-to-stored variance ratios, symmetric model quantiles",np.quantile(pred4/v,[0,.1,.5,.9,1]))
