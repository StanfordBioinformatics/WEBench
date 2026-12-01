# WHY: Construct class-indexed transposed-filter templates using only weight algebra, with fixed whitening and smoothing variants.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load('/work/weights.npz')
def transpose_dictionary(z,k,out_hw,stride=1,pad=(0,0),dilation=1,groups=1):
    # Apply the transpose of a convolutional weight matrix to weight-derived directions.
    B,O,H,Q=z.shape; oo,ii,kh,kw=k.shape; C=ii*groups
    ans=np.zeros((B,C,*out_hw),dtype=np.float64)
    og=O//groups
    for g in range(groups):
        zg=z[:,g*og:(g+1)*og]
        kg=k[g*og:(g+1)*og]
        for a in range(kh):
            iy=np.arange(H)*stride-pad[0]+a*dilation
            vy=(iy>=0)&(iy<out_hw[0])
            for b in range(kw):
                ix=np.arange(Q)*stride-pad[1]+b*dilation
                vx=(ix>=0)&(ix<out_hw[1])
                t=np.einsum('bohw,oi->bihw',zg,kg[:,:,a,b],optimize=True)
                ans[:,g*ii:(g+1)*ii,iy[vy,None],ix[None,vx]]+=t[:,:,vy][:,:,:,vx]
    return ans
def rectnorm(a):
    a=np.maximum(a,0)
    return a/(np.sqrt(np.mean(a*a,axis=(1,2,3),keepdims=True))+1e-12)
c=w['fc2_w']-w['fc2_w'].mean(0)
head=np.maximum(c@w['fc1_w'],0)
head/=np.linalg.norm(head,axis=1,keepdims=True)
Y,X=np.mgrid[:8,:8]
sp=np.exp(-((Y-3.5)**2+(X-3.5)**2)/5)
z=head[:,:,None,None]*sp
z=rectnorm(transpose_dictionary(z,w['conv6_w'],(8,8),pad=(3,0)))
z=rectnorm(transpose_dictionary(z,w['conv5_w'],(8,8),pad=(0,3)))
z=rectnorm(z+transpose_dictionary(z,w['conv4_w'],(8,8),pad=(1,1),groups=4))
z=np.repeat(np.repeat(z,2,2),2,3)/4
d2=rectnorm(transpose_dictionary(z,w['conv3_w'],(16,16),pad=(2,2),dilation=2))
np.save('/work/class_weight_directions_conv2.npy',d2)
A=w['conv2_w'].reshape(64,-1)
evals,U=np.linalg.eigh(A@A.T)
print('Conv2 singular values:',np.round(np.sqrt(evals[::-1]),3))
templates=[]; metrics=[]
for mode in range(3):
    power=[0,.5,1][mode]
    scale=(evals+.10*np.median(evals))**(-power)
    transform=(U*scale)@U.T
    k2=(transform@A).reshape(w['conv2_w'].shape)
    z=rectnorm(transpose_dictionary(d2,k2,(32,32),stride=2,pad=(2,1)))
    img=transpose_dictionary(z,w['conv1_w'],(64,64),stride=2,pad=(1,2))
    # Global centering/scaling is a fixed rendering convention, not a fit to outputs.
    for smooth in [.3,1.,2.]:
        out=np.stack([[gaussian_filter(ch,smooth) for ch in im] for im in img])
        out-=out.mean(axis=(1,2,3),keepdims=True)
        out/=np.sqrt(np.mean(out*out,axis=(1,2,3),keepdims=True))+1e-12
        for contrast in [.6,1.2]:
            final=np.clip(out*contrast,-2,2).astype(np.float32)
            k=len(templates)
            np.save(f'/work/template_{k}.npy',final)
            templates.append(final); metrics.append((mode,smooth,contrast))
np.save('/work/templates.npy',np.stack(templates))
np.save('/work/template_meta.npy',np.array(metrics))
# Class direction alignments with conv2 channel statistics.
D=d2.mean((2,3))
D/=np.linalg.norm(D,axis=1,keepdims=True)
stats=np.stack([D@w['conv2_b'],D@A.mean(1),D@np.linalg.norm(A,axis=1),
                np.linalg.norm(D@A,axis=1)],1)
print('Class / bias alignment / mean alignment / norm alignment / projection norm')
for j in range(16): print(j,np.round(stats[j],4))
print('Built',len(templates),'batches of transposed-weight templates.')
