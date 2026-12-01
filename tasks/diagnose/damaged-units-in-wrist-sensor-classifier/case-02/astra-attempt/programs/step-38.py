# WHY: Select a stable higher-frequency weight reconstruction by convex averaging of already validated parameter-only transforms.
import numpy as np
from scipy.fft import dct
from scipy.linalg import solve
from scipy.optimize import minimize
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
anc=np.load('/work/anchored_cv.npz');good=anc['good'];bad=anc['bad']
A0=q['W1'].reshape(12,2,48);A=z['W1'].reshape(12,2,48)
X=A0-A0.mean(axis=2,keepdims=True);Y=A-A.mean(axis=2,keepdims=True)
YD=dct(A,norm='ortho',axis=2)
pp=np.load('/work/patch_predictions.npz')
models=[('spectral',anc['basecv'],anc['base'][bad])]
for radius,ridge in [(1,.1),(3,.1),(6,.1),(3,.01),(6,.01)]:
    conf=(radius,'constant',0,0,ridge)
    cv=np.zeros((len(good),2,48));cv[:,:,1:]=pp[str(conf)].transpose(0,2,1)
    pad=np.pad(X,((0,0),(0,0),(radius,radius)),mode='reflect')
    F=np.stack([pad[:,:,i:i+48].transpose(0,2,1) for i in range(2*radius+1)],axis=-1).reshape(12,48,-1)
    F=dct(F,axis=1,norm='ortho')[:,1:,:]
    T=dct(Y,axis=2,norm='ortho')[:,:,1:].transpose(0,2,1)
    ff=F[good].reshape(-1,F.shape[2]);yy=T[good].reshape(-1,2)
    scale=np.sqrt((ff**2).mean(axis=0))+1e-8;ff/=scale
    coef=solve(ff.T@ff+ridge*len(ff)*np.eye(ff.shape[1]),ff.T@yy,assume_a='pos')
    pred=np.zeros((3,2,48));pred[:,:,1:]=np.einsum('jtf,fo->jto',F[bad]/scale,coef).transpose(0,2,1)
    models.append((str(conf),cv,pred))
outcv=anc['basecv'].copy();out=anc['base'][bad].copy();mix=[]
for m in range(2):
    # Higher coefficients only; low-frequency coefficients are finalized separately.
    M=np.stack([v[1][:,m,3:].ravel() for v in models],axis=1)
    t=YD[good,m,3:].ravel()
    var=np.var(t)
    def obj(w):return np.mean((M@w-t)**2)+.002*var*np.sum((w-np.ones(len(w))/len(w))**2)
    opt=minimize(obj,np.ones(len(models))/len(models),bounds=[(0,1)]*len(models),
                 constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP',
                 options={'ftol':1e-14,'maxiter':500})
    w=opt.x;mix.append(w)
    outcv[:,m,3:]=sum(wi*v[1][:,m,3:] for wi,v in zip(w,models))
    out[:,m,3:]=sum(wi*v[2][:,m,3:] for wi,v in zip(w,models))
    print('modality',m,'weights',list(zip([v[0] for v in models],np.round(w,4))))
    print('CV MSE base',np.mean((anc['basecv'][:,m,3:]-YD[good,m,3:])**2),
          'ensemble',np.mean((outcv[:,m,3:]-YD[good,m,3:])**2))
np.savez('/work/final_high_frequency.npz',pred=out,cv=outcv,mix=np.array(mix),good=good,bad=bad)
