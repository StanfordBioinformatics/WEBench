# WHY: Analyze equations between supplied conv1 and BN1 weight tensors only,
# estimating patch moments without images, activations, or network evaluations.
import numpy as np
from scipy.optimize import lsq_linear
C=np.asarray(W["conv1_w"]).reshape(96,12)
m=np.asarray(W["bn1_mean"])
v=np.asarray(W["bn1_var"])
mu=np.linalg.lstsq(C,m,rcond=None)[0]
print("mean patch:\n",mu.reshape(3,2,2))
print("mean equation residual RMS",np.sqrt(np.mean((C@mu-m)**2)),
      "relative",np.linalg.norm(C@mu-m)/np.linalg.norm(m))
# Linear map taking the independent entries of a symmetric covariance to
# quadratic forms of the supplied convolution filters.
inds=[(i,j) for i in range(12) for j in range(i,12)]
Q=np.stack([C[:,i]*C[:,j]*(1 if i==j else 2) for i,j in inds],axis=1)
s=np.linalg.lstsq(Q,v,rcond=None)[0]
S=np.zeros((12,12))
for val,(i,j) in zip(s,inds):
    S[i,j]=S[j,i]=val
np.set_printoptions(precision=5,suppress=True,linewidth=150)
print("full covariance linear system condition",np.linalg.cond(Q))
print("full covariance spectrum",np.linalg.eigvalsh(S))
print("full covariance residual RMS",np.sqrt(np.mean((Q@s-v)**2)))
print("full covariance diagonal",np.diag(S).reshape(3,4))
# Translation-stationary covariance, with horizontal and vertical reflection
# symmetry: four spatial-offset types, each with a symmetric color matrix.
pairs=[(a,b) for a in range(3) for b in range(a,3)]
basis=[]
keys=[]
for dr,dc in [(0,0),(0,1),(1,0),(1,1)]:
    for a,b in pairs:
        F=np.zeros((12,12))
        for i in range(12):
            ci,pi=divmod(i,4); ri,si=divmod(pi,2)
            for j in range(12):
                cj,pj=divmod(j,4); rj,sj=divmod(pj,2)
                if tuple(sorted((ci,cj)))==(a,b) and (abs(ri-rj),abs(si-sj))==(dr,dc):
                    F[i,j]=1.
        basis.append(F); keys.append((dr,dc,a,b))
basis=np.asarray(basis)
D=np.einsum("oi,kij,oj->ok",C,basis,C)
coef=np.linalg.lstsq(D,v,rcond=None)[0]
Sst=np.einsum("k,kij->ij",coef,basis)
print("stationary covariance spectrum",np.linalg.eigvalsh(Sst))
print("stationary residual RMS",np.sqrt(np.mean((D@coef-v)**2)))
for dr,dc in [(0,0),(0,1),(1,0),(1,1)]:
    mat=np.zeros((3,3))
    for value,(r,c,a,b) in zip(coef,keys):
        if (r,c)==(dr,dc): mat[a,b]=mat[b,a]=value
    print("covariance at offset",(dr,dc),"\n",mat)
# Stationary color means provide a more strongly identified 3-parameter model.
Cm=C.reshape(96,3,4).sum(axis=2)
muc=np.linalg.lstsq(Cm,m,rcond=None)[0]
print("stationary color mean",muc)
print("stationary mean residual RMS",np.sqrt(np.mean((Cm@muc-m)**2)))
np.savez("/work/moment_analysis.npz",full_cov=S,stationary_cov=Sst,
         stationary_basis=basis,stationary_design=D,stationary_coeff=coef,
         mean_full=mu,mean_color=muc)
