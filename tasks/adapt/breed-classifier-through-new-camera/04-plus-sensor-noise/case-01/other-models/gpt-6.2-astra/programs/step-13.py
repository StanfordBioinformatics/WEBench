# WHY: Align spatial convolution weight products in the camera transfer metric, without evaluating either layer on images.
from pathlib import Path
Path('/work/spat.py').write_text(r'''
import numpy as np
from scipy.linalg import null_space
from inverse import setup
from design import design
def embed_ft(w,N):
    H,W=w.shape[-2:]
    e=np.zeros(w.shape[:-2]+(N,N))
    for i in range(H):
        for j in range(W): e[...,i-H//2,j-W//2]=w[...,i,j]
    return np.fft.fft2(e).conj()
def makegrams(W,o,info,S):
    N=S.shape[-1]
    H=np.cos(2*np.pi*np.fft.fftfreq(N)[:,None]*np.arange(-5,6))@W['cam_blur']
    H=H[:,None]*H
    A=W['cam_gain'][0]*W['cam_mix']
    G=embed_ft(W['conv1_w'],N)
    V=embed_ft(o['conv1_w']*np.sqrt(info['nt'])[:,:,None,None],N)
    E=embed_ft(np.einsum('nchw,ck->nkhw',info['lin'],A),N)*H
    y=np.arange(-2,3).repeat(3)
    x=np.tile(np.arange(-1,2),5)
    D=tuple(2*(t[:,None]-t) for t in (y,x))
    def pm(t):
        ok=(2*np.arange(16)[:,None]+t>=0)&(2*np.arange(16)[:,None]+t<32)
        return ok.astype(float).T@ok/16
    mask=pm(y)*pm(x)
    def apply(metric,F):
        return np.einsum('cdxy,icxy->idxy',metric,F)
    def inner(F,T):
        O=np.empty((32,15,32,15))
        for i in range(32):
            z=(F[i][None]*T.conj()).sum(1)
            C=np.fft.ifft2(z).real
            O[i]=(C[:,D[0],D[1]]*mask).transpose(1,0,2)
        return O.reshape(480,480)
    ES,GS=apply(S,E),apply(S,G)
    M=inner(ES,E)+inner(V,V); M=(M+M.T)*.5
    C=inner(ES,G)
    L=inner(GS,G); L=(L+L.T)*.5
    return M,C,L
def solve2(w2,grams):
    M,C,L=grams
    Bmask=np.kron(np.eye(32),np.ones((15,15)))
    d=M.diagonal()**.5
    # Metric to discourage changes to orientation-insensitive (even-in-filter) components.
    even=M**2/(d[:,None]*d)
    reg=.50*even+np.diag(.50*d**2)+.25*(M*Bmask)
    weight=.57+.43*Bmask
    G=weight*M+reg
    base=w2.reshape(64,480)
    rhs=(weight*(C-M))@base.T
    # Constrain every conv2 (out,in) kernel correction to have zero DC.
    P=np.kron(np.eye(32),null_space(np.ones((1,15))))
    delta=(P@np.linalg.solve(P.T@G@P,P.T@rhs)).T
    v=(base+delta).reshape(w2.shape)
    return v
def spat_report(W,v,grams):
    M,C,L=grams
    base=W['conv2_w'].reshape(64,-1)
    v=v.reshape(base.shape)
    d=v-base
    norm=lambda x:np.linalg.norm(x,axis=-1)
    print("conv2 relative delta global",np.linalg.norm(d)/np.linalg.norm(base),
          "quantiles by output", np.round(np.percentile(norm(d)/norm(base),[0,25,50,75,100]),3))
    def ip(a,G,b): return np.sum((a@G)*b,1)
    for tag,t in [('before',base),('after',v)]:
        rel=np.maximum(ip(t,M,t)+ip(base,L,base)-2*ip(t,C,base),0)/ip(base,L,base)
        print(tag,"signed product error / norm (quantiles)",np.round(np.percentile(rel**.5,[0,25,50,75,100]),3))
    print("max per-kernel DC change",np.abs(d.reshape(64,32,15).sum(2)).max())
''')
import sys
sys.path.insert(0,'/work')
from spat import *
mu,S,bl,m=setup(W)
o,info=design(W)
grams=makegrams(W,o,info,S)
np.savez('/work/grams.npz',M=grams[0],C=grams[1],L=grams[2])
v=solve2(W['conv2_w'],grams)
spat_report(W,v,grams)
o['conv2_w']=v
np.savez('/work/spatial.npz',**o)
