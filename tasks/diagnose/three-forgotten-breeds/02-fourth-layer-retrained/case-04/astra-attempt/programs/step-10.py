# WHY: Measure conv4 alignment with spatial class-coefficient tensors derived from weights, not input activations.
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
W=np.load('/work/weights_copy.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def norm(v): return v/np.maximum(np.linalg.norm(v.reshape(16,-1),axis=1),1e-12).reshape((16,)+(1,)*(v.ndim-1))
def coeff_transpose(v,k):
    # Algebraic contraction of class coefficient tensors with a convolution weight tensor.
    n,oc,h,w=v.shape; _,ic,kh,kw=k.shape
    r=np.zeros((n,ic,h,w))
    for y in range(kh):
        for x in range(kw):
            dy=y-kh//2; dx=x-kw//2
            oy=slice(max(0,-dy),min(h,h-dy)); ox=slice(max(0,-dx),min(w,w-dx))
            iy=slice(max(0,dy),min(h,h+dy)); ix=slice(max(0,dx),min(w,w+dx))
            r[:,:,iy,ix]+=np.einsum('nohw,oi->nihw',v[:,:,oy,ox],k[:,:,y,x],optimize=True)
    return r
def align(v):
    r=np.zeros_like(v)
    k=W['conv4_w']
    for g in range(4):
        sl=slice(g*24,g*24+24)
        r[:,sl]=coeff_transpose(v[:,sl],k[sl])
    return np.sum(v*r,axis=(1,2,3))
C=W['fc2_w']-W['fc2_w'].mean(0)
scores=[]; tags=[]
for power in [1.,2.,3.]:
    for head in ['signed','positive']:
        V=C if head=='signed' else np.maximum(C,0)
        V=np.sign(V)*np.abs(V)**power
        V=V@W['fc1_w']
        for clip in [False,True]:
            U=np.maximum(V,0) if clip else V
            for spatial in ['constant','central']:
                if spatial=='constant': P=np.ones((8,8))
                else:
                    y,x=np.mgrid[:8,:8]; P=np.exp(-((x-3.5)**2+(y-3.5)**2)/8)
                E=U[:,:,None,None]*P
                E=coeff_transpose(E,W['conv6_w'])
                if clip: E=np.maximum(E,0)
                E=coeff_transpose(E,W['conv5_w'])
                E=norm(E)
                a=align(E)
                tag=f'p{power}-{head}-clip{clip}-{spatial}'
                scores.append(a);tags.append(tag)
                print(tag, 'bottom5',np.argsort(a)[:5], 'scores',a)
S=np.array(scores)
print('mean ranks',np.mean([rankdata(s) for s in S],axis=0))
print('bottom3 frequency',(np.argsort(np.argsort(S,axis=1),axis=1)<3).sum(0))
np.savez('/work/spatial_alignment.npz',scores=S,tags=tags)
