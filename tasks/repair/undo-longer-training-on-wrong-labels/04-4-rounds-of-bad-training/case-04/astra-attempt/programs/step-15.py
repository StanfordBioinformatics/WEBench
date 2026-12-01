# WHY: Evaluate alternative first-layer corrections under explicit Gaussian weight priors; no network is run.
import numpy as np
from scipy.optimize import minimize
Z=np.load('/work/source_weights.npz');R=np.load('/work/repair_design.npz');GD=np.load('/work/group_drift_analysis.npz')
A=Z['fc1_w'];Br=R['B_repaired'];Bc=Br-Br.mean(0);L=R['L']
F=Z['conv6_w'].reshape(128,-1);F/=np.linalg.norm(F,axis=1,keepdims=True);G=F@F.T
d,q=np.linalg.eigh(G); f=np.maximum(d-1.,0)
Aq=A@q
def objcov(x):
    va,ta=np.exp(x);cv=va+ta*f
    return .5*(128*np.log(cv).sum()+(Aq*Aq/cv).sum())
rr=minimize(objcov,np.log([.0025,.004]),method='L-BFGS-B',
            bounds=[(np.log(.0005),np.log(.006)),(np.log(.0005),np.log(.02))])
va,ta=np.exp(rr.x);CAi=(q*(1/(va+ta*f)))@q.T
print("input-weight covariance parameters",va,ta)
v=np.ones(128);z=CAi@v/(v@CAi@v)
D=np.zeros((12,2));D[[2,8,10],0]=-1/3;D[3,0]=1;D[[5,9,11],1]=-1/3;D[6,1]=1
Dc=Bc.T@D;Dc-=Dc.mean(0)
coef=np.linalg.lstsq(Dc,A@z,rcond=None)[0];sh=Dc@coef
print("remaining common-coordinate contrast coeff",coef,"full proposed norm",np.linalg.norm(sh)*np.sqrt(128))
nv=float(GD['nv']);tau=float(GD['tau'])
def scores(Ar):
    sa=.5*np.sum((Ar@CAi)*Ar)
    u,s,vt=np.linalg.svd(Ar,full_matrices=False)
    kb=nv+tau*np.maximum(s*s-1.2,0)
    bp=Bc@u
    sb=.5*(11*np.log(kb).sum()+np.sum(bp*bp/kb))
    return sa,sb
base=np.array(scores(A))
print("baseline score components",base)
for eta in [0,.05,.1,.15]:
    for gam in [0,.5,1.]:
        Ar=A-eta*L@A-gam*sh[:,None]
        ds=np.array(scores(Ar))-base
        print("eta/shift",eta,gam,"weight NLL change",ds,"total",ds.sum(),"norm",np.linalg.norm(Ar-A))
np.savez('/work/final_weight_diagnostics.npz',common_shift=sh,common_coeff=coef,va=va,ta=ta)
