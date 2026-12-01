# WHY: Estimate a shared fault component by matching weight moments, then inspect a provisional low-rank repair.
import numpy as np
from scipy.optimize import minimize_scalar
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; b=z['fc1_b']; B=z['fc2_w']; c=z['fc2_b']
groups=[[1,2,11,5],[0,3,8,7],[4,6,9,10]]
T=[];D=[];G=[]
for gr in groups:
    t=np.zeros(12);t[gr[-1]]=1;t[gr[:-1]]=-1/3;t/=np.linalg.norm(t);T.append(t)
    g=np.zeros(12);g[gr]=.25;G.append(g)
    for v in [[1,-1,0],[1,1,-2]]:
        q=np.zeros(12);q[gr[:-1]]=v;q/=np.linalg.norm(q);D.append(q)
T=np.array(T);D=np.array(D);G=np.array(G)
q=np.full(12,-.25);q[[5,7,10]]=.75
m=A.mean(1); mc=m-m.mean()
F=T@B; F-=F.mean(1,keepdims=True)
H=D@B; H-=H.mean(1,keepdims=True)
k=np.sqrt(3)/2
off=np.triu_indices(3,1)
def objective(eta):
    E=F-k*eta*mc
    gram=E@E.T
    return np.sum(gram[off]**2)
fit=minimize_scalar(objective,bounds=(0,1.5),method='bounded')
eta=float(fit.x)
# A second, independent weight moment estimates the same coefficient.
target_energy=np.sum(H*H)/2
roots=np.roots([3*k*k*(mc@mc),-2*k*np.sum(F@mc),np.sum(F*F)-target_energy])
print("eta from cross-group contrast decorrelation:",eta)
print("eta from contrast energy equality:",roots)
shift=(B[[5,7,10]].mean(0)-B[[0,1,2,3,4,6,8,9,11]].mean(0)).mean()
v=shift+eta*mc
Bc=B-np.outer(q,v)
dc=c[[5,7,10]].mean()-c[[0,1,2,3,4,6,8,9,11]].mean()
cc=c-q*dc
F0=T@Bc
F0c=F0-F0.mean(1,keepdims=True)
beta=np.linalg.lstsq(F0c.T,mc,rcond=None)[0]
gamma=np.linalg.lstsq(F0c.T,b-b.mean(),rcond=None)[0]
um=F0c.T@beta
ub=F0c.T@gamma
Ac=A-um[:,None];bc=b-ub
np.set_printoptions(precision=6,linewidth=190,suppress=True)
print("output shift mean/std:",v.mean(),v.std())
print("F corrected Gram:",F0c@F0c.T)
print("beta coefficients (mean weights):",beta)
print("gamma coefficients (bias):",gamma)
print("A correction std / residual mean std:",um.std(),Ac.mean(1).std())
print("b correction std / residual std:",ub.std(),bc.std())
print("fc1 change Frobenius:",np.linalg.norm(Ac-A), "fc2:",np.linalg.norm(Bc-B))
for n,Q in [('target',T),('absent',D),('group',G)]:
    X=Q@Bc
    print(n,"B norms",np.linalg.norm(X,axis=1),"B means",X.mean(1))
    print(n,"BA norms",np.linalg.norm(X@Ac,axis=1),"BA means",(X@Ac).mean(1))
print("target-to-group fc1-induced Gram:",(T@Bc@Ac)@(G@Bc@Ac).T)
print("target-to-group fc2 Gram:",T@Bc@Bc.T@G.T)
print("absent-to-group fc1-induced Gram:",(D@Bc@Ac)@(G@Bc@Ac).T)
print("absent-to-group fc2 Gram:",D@Bc@Bc.T@G.T)
print("A corrected singular values",np.linalg.svd(Ac,compute_uv=False)[:12])
np.savez('/work/provisional_design.npz', A=Ac,b=bc,B=Bc,c=cc,
         eta=eta,beta=beta,gamma=gamma,um=um,ub=ub,v=v,q=q)
