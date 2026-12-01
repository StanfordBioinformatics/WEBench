# WHY: Derive a stationary local-image moment model solely from supplied weight arrays and BN1 statistics.
# No images are generated and no network is evaluated.
import numpy as np
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"].reshape(96,3,4)
H=np.array([[1,-1,-1,1],[1,-1,1,-1],[1,1,-1,-1],[1,1,1,1]],dtype=float)/2
L=np.einsum("ocs,sm->ocm",K,H)
pairs=[(i,j) for i in range(3) for j in range(i,3)]
groups=[(0,),(1,2),(3,)]
cols=[]
for modes in groups:
    for i,j in pairs:
        cols.append(sum(L[:,i,m]*L[:,j,m] for m in modes)*(1 if i==j else 2))
T=np.stack(cols,axis=1)
v=D["bn1_var"]
coef=np.linalg.lstsq(T/v[:,None],np.ones(96),rcond=None)[0]
covs=[]
for gi in range(3):
    S=np.zeros((3,3))
    for val,(i,j) in zip(coef[6*gi:6*(gi+1)],pairs):
        S[i,j]=S[j,i]=val
    covs.append(S)
    print("Haar group",groups[gi],"covariance\n",S,"\neigenvalues",np.linalg.eigvalsh(S))
pred=T@coef
print("Moment-equation relative RMS residual",np.sqrt(np.mean(((pred-v)/v)**2)))
print("Moment design condition number",np.linalg.cond(T/v[:,None]))
Kdc=K.sum(2)
mu=np.linalg.lstsq(Kdc/np.sqrt(v[:,None]),D["bn1_mean"]/np.sqrt(v),rcond=None)[0]
print("Standardised RGB mean",mu,"pixel RGB mean",mu/4+.5)
print("Mean-equation normalised RMS residual",np.sqrt(np.mean(((Kdc@mu-D["bn1_mean"])/np.sqrt(v))**2)))
print("Input coefficient fit residual quantiles",np.quantile((pred-v)/v,[0,.1,.5,.9,1]))
np.savez("/work/moment_model.npz",H=H,T=T,coef=coef,covs=np.array(covs),mu=mu)
