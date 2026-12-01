# WHY: Form regularized inverses of convolutional weight operators and apply them
# to weight-derived coefficient tensors, as a dictionary decomposition.
import numpy as np
from scipy.ndimage import gaussian_filter
import sys
sys.path.insert(0,"/work")
from weight_templates import transpose_kernels
def inverse_kernel(D,K,out_hw,stride=(1,1),padding=(0,0),dilation=(1,1),groups=1,ridge=.1):
    n,co,h,w=D.shape
    sy,sx=stride; ci=K.shape[1]*groups
    assert out_hw==(h*sy,w*sx)
    nc=ci*sy*sx
    fy=2*np.pi*np.fft.fftfreq(h); fx=2*np.pi*np.fft.fftfreq(w)
    H=np.zeros((h,w,co,nc),complex)
    for a in range(K.shape[2]):
        dy=a*dilation[0]-padding[0]; py=dy%sy; uy=dy//sy
        for b in range(K.shape[3]):
            dx=b*dilation[1]-padding[1]; px=dx%sx; ux=dx//sx
            ph=np.exp(1j*(fy[:,None]*uy+fx[None,:]*ux))
            for g in range(groups):
                os=slice(g*(co//groups),(g+1)*(co//groups))
                ii=np.arange(g*(ci//groups),(g+1)*(ci//groups))*sy*sx+py*sx+px
                H[:,:,os,ii]+=ph[:,:,None,None]*K[os,:,a,b][None,None]
    # Per-frequency ridge solution (two CPU threads).
    Dt=np.fft.fft2(D,axes=(-2,-1)).transpose(2,3,1,0)
    HH=H.swapaxes(-1,-2).conj()
    gram=HH@H
    lam=ridge*np.trace(gram,axis1=-2,axis2=-1).real/nc
    lam=np.maximum(lam,lam.mean()*.02)
    gram+=lam[:,:,None,None]*np.eye(nc)[None,None]
    X=np.linalg.solve(gram,HH@Dt)
    X=np.fft.ifft2(X.transpose(3,2,0,1),axes=(-2,-1)).real
    X=X.reshape(n,ci,sy,sx,h,w).transpose(0,1,4,2,5,3).reshape(n,ci,h*sy,w*sx)
    return X
src=open("/work/weight_templates.py").read()
# Store reusable inverse routine using explicit source.
src2='''\ndef inverse_kernel(D,K,out_hw,stride=(1,1),padding=(0,0),dilation=(1,1),groups=1,ridge=.1):
    n,co,h,w=D.shape; sy,sx=stride; ci=K.shape[1]*groups; nc=ci*sy*sx
    assert out_hw==(h*sy,w*sx)
    fy=2*np.pi*np.fft.fftfreq(h); fx=2*np.pi*np.fft.fftfreq(w)
    H=np.zeros((h,w,co,nc),complex)
    for a in range(K.shape[2]):
        dy=a*dilation[0]-padding[0]; py=dy%sy; uy=dy//sy
        for b in range(K.shape[3]):
            dx=b*dilation[1]-padding[1]; px=dx%sx; ux=dx//sx
            ph=np.exp(1j*(fy[:,None]*uy+fx[None,:]*ux))
            for g in range(groups):
                os=slice(g*(co//groups),(g+1)*(co//groups))
                ii=np.arange(g*(ci//groups),(g+1)*(ci//groups))*sy*sx+py*sx+px
                H[:,:,os,ii]+=ph[:,:,None,None]*K[os,:,a,b][None,None]
    Dt=np.fft.fft2(D,axes=(-2,-1)).transpose(2,3,1,0)
    HH=H.swapaxes(-1,-2).conj(); gram=HH@H
    lam=ridge*np.trace(gram,axis1=-2,axis2=-1).real/nc
    lam=np.maximum(lam,lam.mean()*.02)
    gram+=lam[:,:,None,None]*np.eye(nc)[None,None]
    X=np.linalg.solve(gram,HH@Dt)
    X=np.fft.ifft2(X.transpose(3,2,0,1),axes=(-2,-1)).real
    return X.reshape(n,ci,sy,sx,h,w).transpose(0,1,4,2,5,3).reshape(n,ci,h*sy,w*sx)
'''
open("/work/weight_templates.py","w").write(src+src2)
Z=np.load("/work/spatial_templates.npz")
D=inverse_kernel(Z["h1"],W["conv1_w"],(64,64),stride=(2,2),padding=(1,2),ridge=.1)
np.save("/work/inverse_conv1_templates.npy",D)
chars=" .:-=+*#%@"
for u in range(12):
    T=gaussian_filter(D[u].mean(0),2)[::4,::4]
    T=(T-T.min())/(T.max()-T.min()+1e-12)
    print("UNIT",u,"RGB",np.round(D[u].mean((1,2)),3))
    for row in T: print("".join(chars[min(9,int(x*10))]*2 for x in row))
