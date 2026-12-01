# WHY: Construct static pixel-space directions by transposed weight products, with no forward network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load('/work/weights.npz')
def adj(A,T,shape,stride=1,pad=(0,0),dil=1):
    # Adjoint matrix product for a convolution tensor; no biases or forward activations.
    out=np.zeros((T.shape[1],*shape))
    hh,ww=A.shape[1:]
    for ky in range(T.shape[2]):
        iy=np.arange(hh)*stride-pad[0]+ky*dil
        good_y=np.where((iy>=0)&(iy<shape[0]))[0]
        for kx in range(T.shape[3]):
            ix=np.arange(ww)*stride-pad[1]+kx*dil
            good_x=np.where((ix>=0)&(ix<shape[1]))[0]
            v=np.einsum('oi,ohw->ihw',T[:,:,ky,kx],A,optimize=True)
            out[:,iy[good_y,None],ix[None,good_x]]+=v[:,good_y[:,None],good_x[None,:]]
    return out
def support(a):
    # Select positive coordinates of a weight-derived direction, and remove arbitrary scale.
    a=np.maximum(a,0)
    return a/(np.sqrt(np.mean(a*a))+1e-12)
F2=w['fc2_w']-w['fc2_w'].mean(0)
rng=np.random.default_rng(41853)
bank=[];meta=[]
y,x=np.mgrid[:8,:8]
for variant in range(8):
    for j in range(16):
        v=F2[j].copy()
        if variant%2==0:v=np.maximum(v,0)
        if variant>=4:v=v*rng.uniform(.6,1.4,128)
        v=support(w['fc1_w'].T@v)
        width=[1.2,2.2,3.5,1.7][variant//2]
        spatial=np.exp(-((x-3.5)**2+(y-3.5)**2)/(2*width**2))
        A=v[:,None,None]*spatial
        A=support(adj(A,w['conv6_w'],(8,8),pad=(3,0)))
        A=support(adj(A,w['conv5_w'],(8,8),pad=(0,3)))
        # Bypass the changed residual branch: use the fixed identity route.
        A=np.repeat(np.repeat(A,2,axis=1),2,axis=2)
        A=support(adj(A,w['conv3_w'],(16,16),pad=(2,2),dil=2))
        A=support(adj(A,w['conv2_w'],(32,32),stride=2,pad=(2,1)))
        A=adj(A,w['conv1_w'],(64,64),stride=2,pad=(1,2))
        A=gaussian_filter(A,(0,.4,.4))
        A-=A.mean((1,2),keepdims=True)
        A/=np.sqrt(np.mean(A*A))+1e-12
        A=np.clip(A*[.6,1.1][variant%2],-2,2)
        bank.append(A);meta.append((variant,j))
bank=np.asarray(bank)
np.save('/work/adjoint_probes.npy',bank);np.save('/work/adjoint_meta.npy',meta)
for k in range(8):np.save(f'/work/adjoint_batch{k:02}.npy',bank[16*k:16*k+16])
print("Saved",bank.shape,"range",bank.min(),bank.max())
