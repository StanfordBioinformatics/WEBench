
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
