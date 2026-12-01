import numpy as np
from scipy.fft import dct,idct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
groups=[(1, 2), (2, 3), (3, 4), (4, 6), (6, 10), (10, 16), (16, 24), (24, 48)]
def spectral(tr,alpha,cross,nonlinear,power):
    P=C0.copy()
    for h in range(2):
        for lo,hi in groups:
            X=C0[:,:,lo:hi].transpose(0,2,1)
            if not cross:X=X[:,:,[h]]
            if nonlinear:
                X=np.concatenate([X,np.tanh(X/.05)*.05],axis=2)
            X=X.reshape(12,hi-lo,-1)
            y=C[:,h,lo:hi]
            xx=X[tr].reshape(-1,X.shape[-1]);yy=y[tr].ravel()
            penalty=alpha*np.mean(np.sum(xx**2,axis=0))
            coef=np.linalg.solve(xx.T@xx+penalty*np.eye(xx.shape[1]),xx.T@yy)
            P[:,h,lo:hi]=X@coef
    if power:
        for h in range(2):
            target=np.mean(np.linalg.norm(C[tr,h,1:8],axis=1))
            norms=np.linalg.norm(P[:,h,1:8],axis=1)
            P[:,h,1:]*=(target/np.maximum(norms,.02))[:,None]**power
    return P
A0=ini['W1'].reshape(12,2,48);A0=A0-A0.mean(axis=2,keepdims=True)
def conv_features(width,sym,mode):
    fs=[]
    for c in range(2):
        for lag in (range(width+1) if sym else range(-width,width+1)):
            a=A0[:,c]
            if mode=='zero':
                def sh(l):
                    b=np.zeros_like(a)
                    if l>=0:b[:,l:]=a[:,:48-l]
                    else:b[:,:l]=a[:,-l:]
                    return b
            else:
                ap=np.pad(a,((0,0),(width,width)),mode=mode)
                def sh(l):return ap[:,width-l:width-l+48]
            v=sh(lag)
            if sym and lag:v=(v+sh(-lag))/2
            v-=v.mean(axis=1,keepdims=True)
            fs.append(v)
    return np.stack(fs,axis=-1)
weight=np.ones((2,48));weight[:,0]=0;weight[:,:4]=np.array([0,4,2,1])[None,:];weight[:,4:10]=.5;weight[:,10:]=.15
