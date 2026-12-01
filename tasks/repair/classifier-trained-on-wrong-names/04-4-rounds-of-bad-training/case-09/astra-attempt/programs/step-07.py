# WHY: Derive and compare statistical weight-space corrections; all fitting here is to weight coefficients and their Gram matrices, never to examples or outputs.
import numpy as np
from scipy.special import logsumexp
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
G=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
S=np.array([0,1,2,3,5,6,7,8,10]); T=np.array([11,4,9])
X=np.c_[B,b]; Ac=np.c_[A,a]
sm=np.stack([X[g[:3]].mean(0) for g in G]); tm=X[T]
Sc=sm-sm.mean(0); Tc=tm-tm.mean(0)
R=np.concatenate([X[g[:3]]-sm[i] for i,g in enumerate(G)])
E=np.sum(R[:,:128]**2)/6
vs=np.sum(Sc[:,:128]**2)/3; vt=np.sum(Tc[:,:128]**2)/3; cov=np.sum(Sc[:,:128]*Tc[:,:128])/3
F=max(vs-2*E/9,1e-8)
beta=cov/F
atten=np.sqrt(max((vt-beta**2*F)/(2*E/3),.05))
Sigma=np.array([[vs,cov],[cov,vt]])
bayescoef=np.array([F,beta*F+atten*2*E/3])@np.linalg.inv(Sigma)
norm_t=np.sqrt(((F+2*E/3)-F**2/vs)/(vt-cov**2/vs))
norm_s=(F-norm_t*cov)/vs
print("E,F,beta,atten",E,F,beta,atten)
print("target group correction Bayes [source,target]",bayescoef)
print("target group correction norm-matched [source,target]",norm_s,norm_t)
d=tm.mean(0)-sm.mean(0)
v=np.sum(R**2,axis=0)/6
grid=np.r_[0.,np.linspace(.0025,.4,160)]
records={}
for at in [1., .75, float(atten)]:
    var=(at**2/3+1/9)*(0.5*v+0.5*v[:-1].mean())
    ll=-.5*((d[:,None]-grid)**2/var[:,None]+np.log(2*np.pi*var[:,None]))
    mix=np.exp(-grid/.06);mix/=mix.sum()
    for _ in range(2000):
        r=ll+np.log(np.maximum(mix,1e-300))
        r=np.exp(r-logsumexp(r,axis=1)[:,None])
        mix=r.mean(0)
    drift=r@grid
    gain=(at/3+1/9)/(at**2/3+1/9)
    d0=gain*(d-drift)
    print("\natten",at,"prior drift mean",mix@grid,"gain",gain)
    print("s quantiles",np.quantile(drift,[0,.1,.5,.9,1]))
    print("d0 norm,mean,corr(fc1 rowmean)",np.linalg.norm(d0),d0[:-1].mean(),np.corrcoef(d0[:-1],A.mean(1))[0,1])
    for mode,cs,ct in [("raw",0.,1.),("Bayes",*bayescoef),("norm",norm_s,norm_t)]:
        # Fix the otherwise irrelevant common softmax gauge by keeping the source mean at zero.
        Y=X-sm.mean(0)
        Y[T]=ct*Tc+cs*Sc+d0
        Q=Y-Y.mean(0)
        DY=np.stack([Y[g[3]]-Y[g[:3]].mean(0) for g in G])
        pull=DY[:,:128]@Ac
        ratio=np.sum(pull**2)/np.sum(DY[:,:128]**2)
        psource=R[:,:128]@Ac
        print(mode,"target centered norms",np.linalg.norm(Q[T,:128],axis=1),
              "D norms",np.linalg.norm(DY[:,:128],axis=1),
              "D fc1 gain",ratio,"source contrast gain",np.sum(psource**2)/np.sum(R[:,:128]**2))
    records[str(at)]=d0
np.savez("/work/statistical_corrections.npz",
    E=E,F=F,beta=beta,atten=atten,bayescoef=bayescoef,
    normcoef=np.array([norm_s,norm_t]),d0_full=records["1.0"],
    d0_mid=records["0.75"],d0_atten=records[str(float(atten))],
    Sc=Sc,Tc=Tc,R=R)
