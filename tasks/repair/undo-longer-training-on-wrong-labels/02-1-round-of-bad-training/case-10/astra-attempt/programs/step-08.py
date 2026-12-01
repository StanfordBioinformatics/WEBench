# WHY: Assess specificity and stability of a weight-covariance-based reverse shear, without behavioral scoring.
import numpy as np
from scipy.optimize import minimize, minimize_scalar
np.set_printoptions(precision=5,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
Z=np.load("/work/analytic_components.npz")
A0=Z["A0"]; Bc=Z["Bc"]; Bz=Bc-Bc.mean(0)
Ac=W["fc1_w"]-W["fc1_w"].mean(1)[:,None]
P=np.eye(128)-np.ones((128,128))/128
C=W["conv6_w"].reshape(128,-1)
Cs=W["conv6_w"].sum((2,3))
blocks=[]
for K in [C@C.T,Cs@Cs.T]:
    K=P@K@P
    ew,ev=np.linalg.eigh(K);V=ev[:,-12:]
    k=V.T@K@V
    design=np.stack([k.ravel(),np.eye(12).ravel()],axis=1)
    proj=np.eye(144)-design@np.linalg.pinv(design)
    base=A0@P@V
    blocks.append((V,proj,base))
def eval_L(L,ret_H=False):
    H=Bz.T@L@Bz@Ac
    hs=[H@P@V for V,pr,base in blocks]
    def loss(t):
        total=0.
        for hh,(V,pr,base) in zip(hs,blocks):
            g=(base+t*hh).T@(base+t*hh)
            total+=np.sum((pr@g.ravel())**2)
        return total
    fit=minimize_scalar(loss,bounds=(-.4,.6),method="bounded")
    return fit.x,1-fit.fun/loss(0)
L=np.eye(12)-W["mislabel_matrix"].T
true=eval_L(L)
print("True mapping alpha and fractional covariance residual reduction:",true)
rng=np.random.default_rng(938)
null=[]
for _ in range(200):
    perm=rng.permutation(12)
    null.append(eval_L(L[np.ix_(perm,perm)]))
null=np.array(null)
print("Random relabelling alpha quantiles",np.quantile(null[:,0],[0,.1,.25,.5,.75,.9,1]))
print("Random relabelling improvement quantiles",np.quantile(null[:,1],[0,.1,.25,.5,.75,.9,1]))
print("Fractions at least true alpha / improvement",np.mean(null[:,0]>=true[0]),np.mean(null[:,1]>=true[1]))
Hgroups=[]
for rr,t in [([0,4,7],1),([5,6,11],9)]:
    Lg=np.zeros((12,12))
    for r in rr: Lg[r,r]=1; Lg[t,r]=-1
    Hgroups.append(Bz.T@Lg@Bz@Ac)
for ib,(V,pr,base) in enumerate(blocks):
    hh=np.array([H@P@V for H in Hgroups])
    def loss(v):
        Z=base+np.einsum("i,ijk->jk",v,hh)
        return np.sum((pr@(Z.T@Z).ravel())**2)
    fit=minimize(loss,[.15,.15],bounds=[(-.3,.5),(-.3,.5)],method="L-BFGS-B")
    print("Two-group fit",ib,"coefficients",fit.x,"improvement",1-fit.fun/loss(np.zeros(2)))
print("Shear effect row means:",np.max(np.abs(np.array(Hgroups).mean(2))))
np.savez("/work/shear_statistics.npz",Hcat=Hgroups[0],Hdog=Hgroups[1],null=null,true=true)
