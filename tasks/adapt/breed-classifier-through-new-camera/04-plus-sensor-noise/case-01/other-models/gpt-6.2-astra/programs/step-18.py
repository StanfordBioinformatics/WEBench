# WHY: Align frequency-envelope moments of the filter weights with a regularized, protected conv2 DC update.
from pathlib import Path
Path('/work/envelope.py').write_text(r'''
import numpy as np
from scipy.linalg import null_space
from spat import embed_ft
def envelope(W,info,S,nom,v):
    N=S.shape[-1]
    f=np.fft.fftfreq(N)
    y,x=np.meshgrid(f,f,indexing='ij')
    r2=x*x+y*y
    A=W['cam_gain'][0]*W['cam_mix']
    H=np.cos(2*np.pi*f[:,None]*np.arange(-5,6))@W['cam_blur']
    H=H[:,None]*H
    def pw(k):
        return np.einsum('icxy,cdxy,idxy->ixy',k,S,k.conj(),optimize=True).real
    ps=pw(embed_ft(W['conv1_w'],N))
    pc=pw(embed_ft(np.einsum('nchw,ck->nkhw',info['lin'],A),N)*H)
    rad=.5*np.log1p(r2/.04**2)
    hi=r2/(r2+.155**2)
    # Moments of normalized kernel power; smooth variations of radial slope and angular anisotropy.
    modes=np.array([.72*rad, .9*hi, .78*(x*x-y*y)/(r2+.035**2),
                    .78*(2*x*y)/(r2+.035**2)])
    norm=ps.mean((1,2))**.5
    def moment(p):
        return np.einsum('ixy,nxy->in',p/p.sum((1,2),keepdims=True),modes)*norm[:,None]
    Js,Jc=moment(ps),moment(pc)
    ker=W['conv1_w'].sum((2,3))
    sc=S.mean((2,3))
    flat=np.einsum('ic,cd,id->i',ker,sc,ker).clip(0)**.5
    # Preserve the color-DC matrix, the norm of each flat-color projection, and the reference norm vector.
    P=null_space(np.column_stack([ker,flat,norm]).T)
    d=W['conv2_w'].sum((2,3))
    M=nom[0]
    n=M.diagonal()**.5
    even=M**2/(n[:,None]*n)
    U=np.kron(np.eye(32),np.ones((15,1))/15)
    R=U.T@(M+.45*even)@U+np.diag(1.35*norm**2+.60*flat**2)
    rhs=Jc@(d@(Js-Jc)).T
    corr=(P@np.linalg.solve(P.T@(Jc@Jc.T+R)@P,P.T@rhs)).T
    v2=v+corr[:,:,None,None]/15
    return v2,corr,Js,Jc
''')
import sys
sys.path.insert(0,'/work')
from spat import *
from envelope import *
mu,S,bl,m=setup(W)
o,info=design(W)
z=np.load('/work/grams.npz')
nom=tuple(z[k] for k in ('M','C','L'))
v=np.load('/work/tworeg.npz')['conv2_w']
v2,corr,Js,Jc=envelope(W,info,S,nom,v)
d=W['conv2_w'].sum((2,3))
print('envelope update relative to conv2',np.linalg.norm(v2-v)/np.linalg.norm(v))
print('change in tap sums (relative L2)',np.linalg.norm(corr)/np.linalg.norm(d))
print('signature mismatch norms before and after',*[np.linalg.norm(x,axis=0).round(3) for x in [d@(Jc-Js), (d+corr)@Jc-d@Js]])
spat_report(W,v2,nom)
o['conv2_w']=v2
np.savez('/work/env.npz',**o)
