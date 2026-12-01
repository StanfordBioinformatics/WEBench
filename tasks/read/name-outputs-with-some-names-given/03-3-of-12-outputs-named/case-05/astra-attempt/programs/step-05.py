# WHY: Build spatial descriptors by transposing weights onto head-derived directions.
# These constructed arrays are not activations from any source-network input.
import numpy as np
from scipy.special import ndtr
W=dict(np.load("/work/weights_copy.npz"))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def transpose_weight(a,w,stride=1,pad=(0,0),dilation=1,groups=1,outshape=None):
    n,co,h,ww=a.shape
    co2,ci,kh,kw=w.shape
    assert co==co2
    if outshape is None:
        oh=(h-1)*stride-2*pad[0]+dilation*(kh-1)+1
        ow=(ww-1)*stride-2*pad[1]+dilation*(kw-1)+1
    else: oh,ow=outshape
    z=np.zeros((n,ci*groups,oh,ow),dtype=np.float64)
    for g in range(groups):
        aa=a[:,g*(co//groups):(g+1)*(co//groups)]
        wg=w[g*(co//groups):(g+1)*(co//groups)]
        for ky in range(kh):
            ys=np.arange(h)*stride+ky*dilation-pad[0]
            yi=np.flatnonzero((ys>=0)&(ys<oh))
            for kx in range(kw):
                xs=np.arange(ww)*stride+kx*dilation-pad[1]
                xi=np.flatnonzero((xs>=0)&(xs<ow))
                if len(yi)==0 or len(xi)==0: continue
                b=np.einsum('nohw,oi->nihw',aa[:,:,yi][:,:,:,xi],wg[:,:,ky,kx],optimize=True)
                for j,y in enumerate(ys[yi]):
                    z[:,g*ci:(g+1)*ci,y,xs[xi]]+=b[:,:,j,:]
    return z
def project(a,mode):
    if mode!='signed':
        if 'contrast' in mode: a=a-a.mean(0,keepdims=True)
        a=np.maximum(a,0)
        a=a/np.maximum(np.sqrt(np.mean(a*a,axis=tuple(range(1,a.ndim)),keepdims=True)),1e-12)
    return a
F=W['fc2_w']-W['fc2_w'].mean(0)
out={}
for mode in ['signed','positive','contrast','bias_contrast']:
    a=F.copy()
    if mode.startswith('bias'):
        a*=ndtr(W["fc1_b"]/np.linalg.norm(W["fc1_w"],axis=1))
    a=project(a@W['fc1_w'],mode)
    a=np.broadcast_to(a[:,:,None,None],(12,128,8,8)).copy()
    for i,pad in [(6,(3,0)),(5,(0,3)),(4,(1,1)),(3,(2,2)),(2,(2,1)),(1,(1,2))]:
        if i==3:
            a=np.repeat(np.repeat(a,2,axis=2),2,axis=3)/4
        original=a
        if mode.startswith('bias'):
            raw=W[f"conv{i}_w"]
            scale=ndtr(W[f"conv{i}_b"]/np.linalg.norm(raw.reshape(len(raw),-1),axis=1))
            a=a*scale[None,:,None,None]
        a=transpose_weight(a,W[f'conv{i}_w'],stride=2 if i<=2 else 1,pad=pad,
                           dilation=2 if i==3 else 1,groups=4 if i==4 else 1,
                           outshape=(64,64) if i==1 else ((32,32) if i==2 else None))
        if i==4: a=a+original
        if i>1: a=project(a,mode)
    a=a-a.mean(0,keepdims=True)
    a=a/np.maximum(np.sqrt(np.mean(a*a,axis=(1,2,3),keepdims=True)),1e-12)
    out[mode]=a
    mean=a.mean((2,3))
    print(mode, "RGB mean, luminance mean, warm, spatial variation")
    print(np.c_[mean,mean.sum(1),mean[:,0]-mean[:,2],np.std(a.sum(1),axis=(1,2))])
np.savez("/work/spatial_weight_descriptors.npz",**out)
