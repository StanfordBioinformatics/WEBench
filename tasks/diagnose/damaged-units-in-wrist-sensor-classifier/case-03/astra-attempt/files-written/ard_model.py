import numpy as np
from scipy.optimize import minimize
Z=np.load('/work/reconstruction_data.npz');A=Z['A'];A0=Z['A0']
def features(F,rank,constant):
    _,s,vt=np.linalg.svd(F,full_matrices=False)
    T=vt[:rank].T*np.sqrt(12)
    return np.c_[T,np.ones(12)] if constant else T
def ard_predict(T,train,cols,penalty):
    Y=A[np.ix_(train,cols)];Y0=A0[np.ix_(train,cols)]
    F=T[train];n,m=Y.shape;d=F.shape[1]
    scale=max(float(np.mean(Y**2)),1e-5)
    def objective(p):
        v=np.exp(p[:d])*scale; noise=np.exp(p[d])*scale;alpha=p[-1]
        K=(F*v)@F.T+noise*np.eye(n)
        sign,ld=np.linalg.slogdet(K);Ki=np.linalg.inv(K)
        residual=Y-alpha*Y0;Zz=Ki@residual
        val=.5*m*ld+.5*np.sum(residual*Zz)
        H=m*Ki-Zz@Zz.T
        grad=np.r_[.5*v*np.sum(F*(H@F),axis=0),.5*noise*np.trace(H),-np.sum(Y0*Zz)]
        # Mild variance shrinkage prevents single-direction variance explosions.
        val+=penalty*np.sum(np.exp(p[:d]))+.5*penalty*(alpha-1)**2
        grad[:d]+=penalty*np.exp(p[:d]);grad[-1]+=penalty*(alpha-1)
        return val,grad
    p0=np.r_[np.full(d,-np.log(d)),0.,1.]
    opt=minimize(objective,p0,jac=True,method="L-BFGS-B",
                 bounds=[(-10,4)]*d+[(-5,3),(-1,5)],
                 options={"maxiter":180,"ftol":1e-9})
    p=opt.x;v=np.exp(p[:d])*scale;noise=np.exp(p[d])*scale;alpha=p[-1]
    K=(F*v)@F.T+noise*np.eye(len(train))
    pred=alpha*A0[:,cols]+(T*v)@F.T@np.linalg.solve(K,Y-alpha*Y0)
    return pred,(alpha,noise,v.tolist(),bool(opt.success))
