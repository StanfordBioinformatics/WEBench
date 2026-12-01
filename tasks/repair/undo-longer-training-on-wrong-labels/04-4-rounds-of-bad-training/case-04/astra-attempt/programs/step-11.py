# WHY: Compare statistical models of weight drift using incoming-weight summaries, not hidden activations or network behavior.
import numpy as np
from scipy.optimize import minimize, lsq_linear
from scipy.special import expit
Z=np.load('/work/source_weights.npz'); Gd=np.load('/work/group_drift_analysis.npz')
A=Z['fc1_w'];B=Z['fc2_w']
u,s,vt=np.linalg.svd(A,full_matrices=False)
kv=float(Gd['nv'])+float(Gd['tau'])*np.maximum(s*s-1.2,0)
Patt=Gd['Patt']; Sc=Patt-Patt.mean(0)
Sinv=np.linalg.inv(Sc.T@Sc); Y=-Sinv@Sc.T@B; Yu=Y@u
H=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
m=A.mean(1); n=(A*A).sum(1)
features={
    'constant':np.ones((128,1)),
    'mean':np.c_[np.ones(128),m/.01],
    'norm':np.c_[np.ones(128),(n-n.mean())/.1],
    'mean_norm':np.c_[np.ones(128),m/.01,(n-n.mean())/.1],
    'sigmoid':np.c_[np.ones(128),expit((m+.01)/.008)],
    'sigmoid_norm':np.c_[np.ones(128),expit((m+.01)/.008),(n-n.mean())/.1],
}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,X in features.items():
    XU=X.T@u; p=X.shape[1]
    def obj(x):
        mu=x[:p]@XU
        vc,vd=np.exp(x[p:])
        Psi=H@np.diag([2*vc,2*vd])@H.T
        C=kv[:,None,None]*Sinv[None,:,:]+Psi
        Ci=np.linalg.inv(C)
        e=(Yu-mu).T
        return .5*(np.linalg.slogdet(C)[1].sum()+np.einsum('ki,kij,kj->',e,Ci,e))
    init=np.r_[np.full(p,0.),np.log(float(Gd['vc'])),np.log(float(Gd['vd']))];init[0]=.0537
    opt=minimize(obj,init,method='L-BFGS-B',bounds=[(-.1,.15)]*p+[(np.log(1e-6),np.log(.02)),(np.log(1e-7),np.log(.01))],
                 options={'maxiter':300,'ftol':1e-12})
    coef=opt.x[:p]; vc,vd=np.exp(opt.x[p:])
    muvec=X@coef
    # BIC uses 128 paired weight coordinates, not any data examples.
    print(name,"coef",coef,"mean range",(muvec.min(),muvec.max()),"sd",np.sqrt([vc,vd]),
          "objective",opt.fun,"BIC",2*opt.fun+(p+2)*np.log(128),"success",opt.success)
    if name in ('sigmoid','sigmoid_norm','mean_norm'):
        Psi=H@np.diag([2*vc,2*vd])@H.T
        Cov=(u*kv)@u.T
        Wp=np.kron(np.linalg.inv(Sinv),np.linalg.inv(Cov))
        Rp=np.kron(np.linalg.inv(Psi),np.eye(128))
        Prec=Wp+Rp;rhs=Wp@Y.reshape(-1)+Rp@np.tile(muvec,2)
        Ch=np.linalg.cholesky(Prec)
        qopt=lsq_linear(Ch.T,np.linalg.solve(Ch,rhs),bounds=(0,np.inf),tol=1e-11)
        Q=qopt.x.reshape(2,128)
        B0=B+Patt@Q
        print("  Q stats",np.c_[Q.mean(1),Q.std(1),Q.min(1),Q.max(1)],"correlation",np.corrcoef(Q)[0,1])
        print("  low-mean rows Q",Q[:,np.argsort(m)[:12]])
        np.savez('/work/drift_'+name+'.npz',Q=Q,B0=B0,coef=coef,muvec=muvec,vc=vc,vd=vd,nll=opt.fun)
