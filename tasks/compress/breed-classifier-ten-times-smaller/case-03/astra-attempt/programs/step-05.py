# WHY: Build geometry-only kernel transformations and weight-derived channel importance.
# No inputs, outputs, or hidden activations are computed.
import numpy as np
from pathlib import Path
z=np.load("/work/source_weights.npz")

code=r'''
import numpy as np
from scipy.linalg import svd

def occupancy(n, out, stride, offset):
    p=stride*np.arange(out)+int(offset)
    return float(np.mean((p>=0)&(p<n)))

def interp(t):
    t=float(np.clip(t,-1,1))
    lo=int(np.floor(t)); hi=int(np.ceil(t))
    if lo==hi: return [(lo,1.)]
    return [(lo,hi-t),(hi,t-lo)]

def geometry_kernel(w, source_n, source_out, source_stride,
                    source_offsets_y, source_offsets_x,
                    target_n, target_out, target_stride,
                    contract_y=1., contract_x=1., pool=False, gain=1.):
    # pool=True composes a 2x2 linear average with the source convolution.
    dst=np.zeros((w.shape[0],w.shape[1],3,3))
    us=[0,1] if pool else [0]
    target_occ=np.array([[occupancy(target_n,target_out,target_stride,y)*
                          occupancy(target_n,target_out,target_stride,x)
                          for x in [-1,0,1]] for y in [-1,0,1]])
    for iy,dy in enumerate(source_offsets_y):
        for ix,dx in enumerate(source_offsets_x):
            for uy in us:
                for ux in us:
                    if pool:
                        sy=occupancy(source_n,source_out//2,source_stride*2,dy+uy*source_stride)
                        sx=occupancy(source_n,source_out//2,source_stride*2,dx+ux*source_stride)
                    else:
                        sy=occupancy(source_n,source_out,source_stride,dy)
                        sx=occupancy(source_n,source_out,source_stride,dx)
                    for ty,ay in interp(dy*contract_y+uy):
                        for tx,ax in interp(dx*contract_x+ux):
                            dst[:,:,ty+1,tx+1] += (w[:,:,iy,ix] *
                                gain*ay*ax*sy*sx/(len(us)**2*target_occ[ty+1,tx+1]))
    return dst,target_occ

def residual_geometry(w, gain=1.6):
    # Source: residual convolution on a pooled 8x8 grid.
    # Target: convolution with stride 2 on a 16x16 grid.
    dst=np.zeros_like(w)
    occ=np.array([[occupancy(16,8,2,y)*occupancy(16,8,2,x)
                   for x in [-1,0,1]] for y in [-1,0,1]])
    for iy,dy in enumerate([-1,0,1]):
        for ix,dx in enumerate([-1,0,1]):
            source_occ=(1-abs(dy)/8)*(1-abs(dx)/8)
            for uy in [0,1]:
                for ux in [0,1]:
                    ty=int(np.clip(dy+uy,-1,1))
                    tx=int(np.clip(dx+ux,-1,1))
                    dst[:,:,ty+1,tx+1]+=w[:,:,iy,ix]*(gain*.25*source_occ/occ[ty+1,tx+1])
    return dst,occ

def feature_matrix(k,b,occ,dc_weight=2.,bias_weight=1.):
    # A quadratic metric on kernel coefficients, their integrated sums, and biases.
    e=k*occ[None,None,:,:]
    return np.concatenate([e.reshape(len(k),-1),
        np.sqrt(dc_weight)*e.sum((2,3)),bias_weight*b[:,None]],axis=1)

def dc_factor(k,occ,importance=None):
    # Each depthwise filter preserves the integrated coefficient of every output row.
    e=k*occ[None,None,:,:]
    p=e.sum((2,3))
    wt=np.ones(len(k)) if importance is None else importance
    dw=np.empty((k.shape[1],1,3,3))
    for i in range(k.shape[1]):
        denom=np.sum(wt*p[:,i]**2)
        if denom>1e-24:
            d=np.einsum('o,ohw->hw',wt*p[:,i],e[:,i])/denom
        else:
            d=np.zeros((3,3)); d[1,1]=1.
        dw[i,0]=d/occ
    return dw,p[:,:,None,None]
'''
Path("/work/weight_compression.py").write_text(code)
exec(code)

ks={}; os={}
ks[0]=np.load("/work/stem_projected.npy")
os[0]=np.outer([31/32,1,31/32],[31/32,1,31/32])
ks[1],os[1]=geometry_kernel(z["conv2_w"],32,16,2,[-2,-1,0,1,2],[-1,0,1],32,16,2,.5,1.)
ks[2],os[2]=geometry_kernel(z["conv3_w"],16,16,1,[-2,0,2],[-2,0,2],16,16,1,.5,.5)
ks[3],os[3]=residual_geometry(np.load("/work/residual_kernel.npy"))
ks[4],os[4]=geometry_kernel(z["conv5_w"],8,8,1,[0],range(-3,4),8,8,1,1.,1/3)
ks[5],os[5]=geometry_kernel(z["conv6_w"],8,8,1,range(-3,4),[0],8,4,2,1/3,1.,pool=True)

# A fixed algebraic head folding rule based on positive/negative coefficient energy.
aug=np.c_[z["fc1_w"],z["fc1_b"]]
positive=np.sum(np.maximum(aug,0)**2,axis=1)
negative=np.sum(np.minimum(aug,0)**2,axis=1)
slope=positive/(positive+negative)
head=(z["fc2_w"]*slope)@z["fc1_w"]
hb=(z["fc2_w"]*slope)@z["fc1_b"]+z["fc2_b"]
head-=head.mean(0,keepdims=True)
hb-=hb.mean()
print("Head folding slopes:",np.round(np.quantile(slope,[0,.1,.25,.5,.75,.9,1]),4))

# Channel importance uses squared coefficient paths, not any network evaluation.
imp={}
imp[5]=np.sum(head**2,axis=0)+1e-12
raw={0:z["conv1_w"],1:z["conv2_w"],2:z["conv3_w"],
     3:np.load("/work/residual_kernel.npy"),4:z["conv5_w"],5:z["conv6_w"]}
for j in range(4,-1,-1):
    nxt=raw[j+1]
    energy=np.sum(nxt*nxt,axis=(2,3)) + .25*np.sum(nxt,axis=(2,3))**2
    imp[j]=imp[j+1]@energy
for j in range(6):
    imp[j]/=imp[j].mean()
    print("Layer",j+1,"importance range",np.round([imp[j].min(),imp[j].max()],3))
    if j:
        dw,pw=dc_factor(ks[j],os[j],imp[j])
        approx=pw*dw[:,0][None,:,:,:]
        a=feature_matrix(ks[j],np.zeros(len(ks[j])),os[j])
        b=feature_matrix(approx,np.zeros(len(ks[j])),os[j])
        print("  fixed-DC factor relative weight error",
              round(float(np.sqrt(np.sum(imp[j][:,None]*(a-b)**2)/np.sum(imp[j][:,None]*a*a))),4))
np.savez("/work/geometry.npz",
         **{f"k{j}":ks[j] for j in ks}, **{f"o{j}":os[j] for j in os},
         **{f"importance{j}":imp[j] for j in imp},
         head=head,head_b=hb,head_slope=slope)
