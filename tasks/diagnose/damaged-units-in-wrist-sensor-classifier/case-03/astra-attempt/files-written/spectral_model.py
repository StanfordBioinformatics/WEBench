import numpy as np
Z=np.load('/work/reconstruction_data.npz')
A=Z['A'];A0=Z['A0']
def spectral_prior(train,bw,ridge,cross,intercept):
    out=np.zeros_like(A)
    for k in range(48):
        kk=np.arange(48)
        wk=np.exp(-.5*((kk-k)/max(bw,.001))**2)
        use=wk>1e-5
        for m in range(2):
            cols=[m*48]
            if cross:cols.append((1-m)*48)
            x=np.stack([A0[train[:,None],q+kk[use][None,:]].ravel() for q in cols],axis=1)
            xx=np.stack([A0[:,q+k] for q in cols],axis=1)
            if intercept:
                x=np.c_[x,np.ones(len(x))*.1]
                xx=np.c_[xx,np.ones(12)*.1]
            y=A[train[:,None],m*48+kk[use][None,:]].ravel()
            ww=np.tile(wk[use],len(train))
            reg=ridge*np.eye(x.shape[1])
            prior=np.zeros(x.shape[1]);prior[0]=1
            coef=np.linalg.solve(x.T@(ww[:,None]*x)+reg,x.T@(ww*y)+reg@prior)
            out[:,m*48+k]=xx@coef
    # Bias prior uses the recovered bias and an intercept, not a network activation.
    x=np.c_[A0[train,96],np.ones(len(train))*.1]
    coef=np.linalg.solve(x.T@x+ridge*np.eye(2),x.T@A[train,96]+ridge*np.array([1.,0.]))
    out[:,96]=np.c_[A0[:,96],np.ones(12)*.1]@coef
    return out
