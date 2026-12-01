# WHY: Build camera/source kernel Gram matrices and quantify recoverability in the original conv1 footprint.
from pathlib import Path
Path('/work/inverse.py').write_text(r'''
import numpy as np
from pr2 import spec_rgb,N
from prior import ry,rx
def reflect(i):
    return 63-np.abs(i%126-63)
def axisop(offsets,blur,center,kind,n=64):
    # Averages, over positions, the 1D lag weights for a pair of linear kernel operators.
    ind=np.asarray(offsets)
    i_lo,i_hi=ind.min()-5,ind.max()+5
    r=np.arange(i_lo,i_hi+1)
    lag=np.arange(i_lo-i_hi,i_hi-i_lo+1)
    out=0.
    prob=np.full(32,(1-center)/32)
    prob[16]+=center
    for pos,q in zip(range(0,n,2),prob):
        if q==0: continue
        B=np.zeros((len(ind),len(r)))
        d=np.zeros_like(B)
        for j,i in enumerate(ind):
            if 0<=pos+i<n:
                np.add.at(B[j],reflect(pos+i+np.arange(-5,6))-pos-i_lo,blur)
                d[j,i-i_lo]=1.
        m1,m2={'dd':(d,d),'bd':(B,d),'bb':(B,B)}[kind]
        c=np.empty((len(ind),len(ind),len(lag)))
        for j in range(len(ind)):
            for k in range(len(ind)):
                c[j,k]=np.correlate(m1[j],m2[k],'full')
        out+=q*c
    return lag,out
def blocks(S,blur,center=0.0):
    K=np.fft.ifft2(S).real
    res={}
    for name in ['dd','bd','bb']:
        ly,y=axisop(np.arange(-1,2),blur,center,name)
        lx,x=axisop(np.arange(-2,3),blur,center,name)
        res[name]=np.einsum('ijy,klx,ab yx->aikbjl',y,x,K[:,:,ly[:,None],lx],optimize=True).reshape(3,15,3,15)
    return res
def matrices(bl,W,mu):
    A=float(W['cam_gain'][0])*W['cam_mix']
    A45=np.kron(A,np.eye(15))
    n0,n1=W['cam_noise']
    vnoise=16*(n0**2+n1**2*(.5+A@mu/4))
    ps=lambda i: ((2*np.arange(32)[:,None]+i>=0)&(2*np.arange(32)[:,None]+i<64)).mean(0)
    valid=ps(ry)*ps(rx)
    return dict(ZS=A45@bl['bd'].reshape(45,45),
                ZZ0=A45@bl['bb'].reshape(45,45)@A45.T, SS=bl['dd'].reshape(45,45),
                NN=np.diag(np.repeat(vnoise,15)*np.tile(valid,3)))
def setup(W,center=0):
    pr=np.load('/work/pr2.npz')
    mu=pr['mu']
    S=spec_rgb(pr['p'])
    bl=blocks(S,W['cam_blur'],center)
    mat=matrices(bl,W,mu)
    return mu,S,bl,mat
def wien(W,mat):
    w=W['conv1_w'].reshape(32,45)
    return np.linalg.solve(mat['ZZ0']+mat['NN'],mat['ZS']@w.T).T
def ip(x,m,y):
    return ((x@m)*y).sum(1)
def report(W,mat,u):
    w=W['conv1_w'].reshape(32,45)
    SS=ip(w,mat['SS'],w)
    C=ip(u,mat['ZS'],w)
    Z=ip(u,mat['ZZ0']+mat['NN'],u)
    noise=ip(u,mat['NN'],u)
    L2=(u*u).sum(1)**.5
    print('i   correlation   normratio   noise-fraction  luma-DC-delta  norm-z')
    A=float(W['cam_gain'][0])*W['cam_mix']
    delta=u.reshape(32,3,15).sum(2)@A-w.reshape(32,3,15).sum(2)
    for i in range(32):
        print(i, *np.round([C[i]/np.sqrt(Z[i]*SS[i]),np.sqrt(Z[i]/SS[i]),noise[i]/Z[i],delta[i].sum(),L2[i]],3))
''')
import sys
sys.path.insert(0,'/work')
from inverse import *
mu,S,bl,mat=setup(W)
u=wien(W,mat)
report(W,mat,u)
