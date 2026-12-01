# WHY: Recover local input moments from conv1 weights and stored BN moments; no network is run.
import numpy as np
from scipy.optimize import least_squares
K = np.asarray(W["conv1_w"]).reshape(96,12)
var = np.asarray(W["bn1_var"])
mean = np.asarray(W["bn1_mean"])
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.stack([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
coef = np.linalg.lstsq(D,var,rcond=None)[0]
C = np.zeros((12,12))
for (i,j),v in zip(pairs,coef):
    C[i,j]=C[j,i]=v
mu = np.linalg.lstsq(K,mean,rcond=None)[0]
print("full covariance design condition:", np.linalg.cond(D))
print("full mean:", mu.reshape(3,2,2))
print("full mean residual RMS:", np.sqrt(np.mean((K@mu-mean)**2)))
print("full covariance eigenvalues:", np.linalg.eigvalsh(C))
print("full variance relative residual RMS:", np.sqrt(np.mean(((D@coef-var)/var)**2)))
print("full covariance:\n",np.round(C,4))
# Stationary, reflection-symmetric 2x2 covariance: four displacement classes, each with a symmetric RGB matrix.
bases=[]; labels=[]
for disp in range(4):
    for c in range(3):
        for d in range(c,3):
            B=np.zeros((12,12))
            for i in range(4):
                for j in range(4):
                    if (i^j)==disp:
                        B[c*4+i,d*4+j]=1
                        B[d*4+j,c*4+i]=1
            bases.append(B); labels.append((disp,c,d))
bases=np.array(bases)
DS=np.einsum("oi,kij,oj->ok",K,bases,K)
for weighted in (False,True):
    weights=1/np.maximum(var,0.02) if weighted else np.ones(96)
    cs=np.linalg.lstsq(DS*weights[:,None],var*weights,rcond=None)[0]
    Cs=np.einsum("k,kij->ij",cs,bases)
    print("\nstationary, weighted =",weighted)
    print("relative variance residual RMS:",np.sqrt(np.mean(((DS@cs-var)/var)**2)))
    print("eigenvalues:",np.round(np.linalg.eigvalsh(Cs),6))
    for disp in range(4):
        print("displacement",disp, np.round(Cs[::4,disp::4],5))
    np.savez("/work/moments_"+str(weighted)+".npz",cov=Cs,coef=cs)
M=K.reshape(96,3,4).sum(axis=2)
mu3=np.linalg.lstsq(M,mean,rcond=None)[0]
print("\nstationary mean:",mu3, "pixel mean:",.5+.25*mu3)
print("stationary mean residual RMS:",np.sqrt(np.mean((M@mu3-mean)**2)))
np.savez("/work/moment_system.npz",K=K,var=var,mean=mean,bases=bases,DS=DS,mu3=mu3,fullcov=C)
