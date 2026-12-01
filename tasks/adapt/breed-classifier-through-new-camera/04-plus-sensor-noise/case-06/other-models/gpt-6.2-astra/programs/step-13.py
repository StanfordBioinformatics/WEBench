# WHY: Measure PSD-weighted Gram matrices of spatially translated first-layer weight tensors, including their camera composition, and their contractions with conv2 weights.
src=r'''
import numpy as np
import metric as m,first as f
def compgram(A,B,PSD):
    # Inner products of translated FIR coefficients, not responses on images. The offset grid is the conv2 stencil.
    S=np.einsum('icxy,cdxy->idxy',A.conj(),PSD,optimize=True)
    sh=np.array([(2*i,2*j) for i in range(-2,3) for j in range(-1,2)])
    diff=sh[:,None]-sh[None,:]
    G=np.zeros((len(A),15,len(B),15))
    for i in range(len(A)):
        X=np.sum(S[i]*B,axis=1)
        R=np.fft.ifft2(X,axes=(-2,-1)).real
        G[i]=R[:,diff[:,:,0],diff[:,:,1]].transpose(1,0,2)
    return G.reshape(len(A)*15,len(B)*15)
def grams(W,M,c,wp):
    nn=m.N; H=np.zeros((nn,nn));H[:11,:11]=np.outer(m.bd,m.bd)
    HB=np.fft.fft2(np.roll(H,(-5,-5),axis=(0,1))).real
    def ft(A): return np.fft.fft2(A.reshape(-1,3,3,5),s=(nn,nn),axes=(-2,-1))
    k,a,nl,nv=c['params']; ww=ft(m.w);wpy=ft(wp)
    wx=np.einsum('ocij,oc,cd->odij',wpy,k,m.cmix,optimize=True)*HB
    wn=wpy*np.sqrt(nv)[:,:,None,None]
    I=np.broadcast_to(np.eye(3)[:,:,None,None],M.shape)
    Gxx=compgram(ww,ww,M);Gxy=compgram(ww,wx,M);Gys=compgram(wx,wx,M);Gyn=compgram(wn,wn,I)
    return Gxx,Gxy,Gys,Gyn
'''
open('/work/comp.py','w').write(src)
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f,detail as d,spline as s,comp
M=m.setup(W,False); c=f.build(W,.78,.34,False); wp,bp,g=d.finish1(c)
Gxx,Gxy,Gys,Gyn=comp.grams(W,M,c,wp)
v=W['conv2_w'].reshape(64,-1)
diag=lambda CG:np.sum((v@CG)*v,axis=1)
sx,cv,sy,ny=[diag(vv) for vv in (Gxx,Gxy,Gys,Gyn)]
print('norm of signed composition relative to conv2 norm',np.percentile(np.sqrt(sx)/np.linalg.norm(v,axis=1),[0,10,50,90,100]).round(2))
print('metric ratios: signed norms (camera/clean), cosine similarity, fraction white noise')
print(np.round(np.percentile([np.sqrt((sy+ny)/sx),cv/np.sqrt(sx*(sy+ny)),np.sqrt(ny/(sy+ny))],[0,10,50,90,100],axis=1),3))
D2=(W['conv2_w']*s.conv2mask()).sum(axis=(-2,-1)); b=W['conv2_b']
mu2=np.linalg.lstsq(np.c_[D2,np.ones(64)],-b,rcond=None)[0]
print('BN implied first feature reference means from conv2 DC weights, common offset',mu2.round(2))
