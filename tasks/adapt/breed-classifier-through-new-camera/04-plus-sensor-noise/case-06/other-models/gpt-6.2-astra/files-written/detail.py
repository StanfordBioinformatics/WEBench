
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import cholesky
import metric as m,first as f
def finish1(c):
    w=m.w.reshape(32,45)
    k,a,nl,nv=c['params']
    wp0=c['wp'];wp=wp0.copy();bp=c['bp'].copy()
    # Fix most of the slowly varying neutral response; normalize the rest in the spatial-colour metric.
    sm=np.outer([.26,.48,.26],[.10,.22,.36,.22,.10]).ravel()
    l=m.U[0]; srcgrey=np.outer(l,sm).ravel()
    n1=[];nth=[];gains=[]
    for j in range(32):
        Sxy,Syy=c['sk'][j]
        M=k[j,:,None]*m.cmix
        # DC luminance combination in observed colour space (green emphasis for low noise).
        grey=np.outer(np.array([.18,.62,.20])/np.sum(M,axis=1),sm).ravel()
        strength=(wp[j].reshape(3,15).sum(axis=1)@M).sum()
        df=.90*strength*grey
        # Solve for the detail scaling that repairs the tensor norm, keeping df unchanged.
        dw=wp[j]-df
        aa=dw@Syy@dw;bb=dw@Syy@df;cc=df@Syy@df-c['n0'][j]**2
        gain=max(1.,min(1.60,(-bb+np.sqrt(max(0.,bb**2-aa*cc)))/max(aa,1e-14)))
        gain=1+(gain-1)*.96
        wp[j]+=dw*(gain-1)
        # Recenter in analytic camera space, with a small soft threshold for the noise floor.
        mus=np.outer(c['muys'][j],m.valid).ravel()
        bp[j]-=(wp[j]-wp0[j])@mus
        nn=np.sqrt(np.sum((wp[j].reshape(3,15)**2)*nv[j,:,None]*m.valid))
        delta=.45*(1-c['align'][j]**2)*nn**2/c['n0'][j]
        bp[j]-=delta
        n1.append(np.sqrt(wp[j]@Syy@wp[j]))
        nth.append(delta);gains.append(gain)
    return wp,bp,np.array([gains,n1,nth])
def gramcam(W):
    c=f.build(W,0,1,False)
    Sigma=c['sk'][0][1]
    mean=np.outer(c['muys'][0],m.valid).ravel()
    G=np.zeros((46,46))
    G[:45,:45]=Sigma
    G+=np.outer(np.r_[mean,1.],np.r_[mean,1.])
    return G
def nnweights(V,vg,keep,G,ang=.72,lam=.20):
    # Align the normalized affine filter vectors by a nonnegative cone combination of similarly directed vectors.
    keep=np.array(keep,int)
    L=cholesky(G,lower=True)
    U=V[keep]@L; d=np.linalg.norm(U,axis=1);U=U/d[:,None]
    T=vg@L;dt=np.linalg.norm(T);T/=dt
    cos=U@T
    allowed=cos>ang
    if allowed.sum()==0: allowed[np.argmax(cos)]=True
    ind=np.where(allowed)[0]
    A=U[ind].T
    penalty=lam*np.maximum(.005,1.-cos[ind]) # discourage synthesis from divergent affine directions
    sol=nnls(np.r_[A,np.diag(np.sqrt(penalty))],np.r_[T,np.zeros(len(ind))])[0]
    a=np.zeros(len(V))
    a[keep[ind]]=sol*dt/d[ind]
    err=np.linalg.norm(A@sol-T); cone=(np.sum(sol*(1.-cos[ind])**1.5))
    return a,err,cone
def rampvectors(ts):
    # Smoothed green intensity at the centre of the patch; zero weight on far taps for better behavior at the image edges.
    v=np.zeros((3,3,5))
    v[1,:,1:4]=np.outer([.14,.72,.14],[.14,.72,.14])
    ts=np.asarray(ts)
    return np.stack([np.r_[(-v if sign<0 else v).ravel(),-sign*val] for val,sign in ts],axis=0)
def gcoord(beta):
    return 2*((1+m.cmix[1].sum()*(2*np.asarray(beta)-1))**m.gamma[1]-1)
