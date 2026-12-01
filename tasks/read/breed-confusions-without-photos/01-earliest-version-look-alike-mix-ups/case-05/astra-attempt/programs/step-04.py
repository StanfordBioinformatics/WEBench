# WHY: Build backward filter-composition templates from head-weight directions.
# No input is supplied to the network and no forward activation is computed.
import numpy as np
from scipy.ndimage import zoom
def transpose_kernel(v, w, insize, stride=1, pad=(0,0), dilation=1, groups=1):
    n,oc,oh,ow=v.shape
    ic=w.shape[1]*groups
    out=np.zeros((n,ic,*insize))
    opg=oc//groups; ipg=ic//groups
    yy0=np.arange(oh)*stride-pad[0]
    xx0=np.arange(ow)*stride-pad[1]
    for ky in range(w.shape[2]):
        yy=yy0+ky*dilation
        iy=np.flatnonzero((yy>=0)&(yy<insize[0]))
        for kx in range(w.shape[3]):
            xx=xx0+kx*dilation
            ix=np.flatnonzero((xx>=0)&(xx<insize[1]))
            for g in range(groups):
                z=np.einsum('nohw,oi->nihw',
                    v[:,g*opg:(g+1)*opg][:,:,iy][:,:,:,ix],
                    w[g*opg:(g+1)*opg,:,ky,kx], optimize=True)
                for a,y in enumerate(yy[iy]):
                    out[:,g*ipg:(g+1)*ipg,y,xx[ix]] += z[:,:,a,:].transpose(2,0,1)
    return out
# Save this weight-algebra helper for later reuse.
import inspect
# Source is written explicitly because inspect may not retrieve sandbox functions.
src='''import numpy as np
def transpose_kernel(v,w,insize,stride=1,pad=(0,0),dilation=1,groups=1):
 n,oc,oh,ow=v.shape; ic=w.shape[1]*groups
 out=np.zeros((n,ic,*insize)); opg=oc//groups; ipg=ic//groups
 yy0=np.arange(oh)*stride-pad[0]; xx0=np.arange(ow)*stride-pad[1]
 for ky in range(w.shape[2]):
  yy=yy0+ky*dilation; iy=np.flatnonzero((yy>=0)&(yy<insize[0]))
  for kx in range(w.shape[3]):
   xx=xx0+kx*dilation; ix=np.flatnonzero((xx>=0)&(xx<insize[1]))
   for g in range(groups):
    z=np.einsum("nohw,oi->nihw",v[:,g*opg:(g+1)*opg][:,:,iy][:,:,:,ix],w[g*opg:(g+1)*opg,:,ky,kx],optimize=True)
    for a,y in enumerate(yy[iy]):
     for b,x in enumerate(xx[ix]):
      out[:,g*ipg:(g+1)*ipg,y,x]+=z[:,:,a,b]
 return out
'''
open("/work/weight_algebra.py","w").write(src)
exec(src)
F=np.asarray(W["fc2_w"]).copy()
for inds in ([0,3,5,6],[1,2,4,7]):
    F[inds]-=F[inds].mean(0)
T=F@W["fc1_w"]
v=np.zeros((8,128,8,8))
v[:,:,3:5,3:5]=T[:,:,None,None]
saved={}
def norm(v):
    return v/(np.sqrt(np.mean(v*v,axis=(1,2,3),keepdims=True))+1e-30)
for layer,insize,pad in [(6,(8,8),(3,0)),(5,(8,8),(0,3))]:
    v=transpose_kernel(np.maximum(v,0),W[f"conv{layer}_w"],insize,pad=pad)
    v=norm(v); saved[f"back{layer}"]=v
r=np.maximum(v,0)
v=norm(r+transpose_kernel(r,W["conv4_w"],(8,8),pad=(1,1),groups=4))
v=np.repeat(np.repeat(np.maximum(v,0),2,axis=2),2,axis=3)/4
v=norm(transpose_kernel(v,W["conv3_w"],(16,16),pad=(2,2),dilation=2))
v=norm(transpose_kernel(np.maximum(v,0),W["conv2_w"],(32,32),stride=2,pad=(2,1)))
saved["conv1_coeff"]=v
p=transpose_kernel(np.maximum(v,0),W["conv1_w"],(64,64),stride=2,pad=(1,2))
saved["templates"]=p
np.savez("/work/backward_templates.npz",**saved)
chars=" .:-=+*#%@"
for j in range(8):
    im=p[j]
    sm=im.reshape(3,16,4,16,4).mean(axis=(2,4))
    gray=sm.mean(0)
    lo,hi=np.quantile(gray,[.03,.97])
    ix=np.clip(((gray-lo)/(hi-lo+1e-20)*9).astype(int),0,9)
    print("\nCLASS",j,"RGB mean",np.round(im.mean((1,2)),3),
          "RGB central",np.round(im[:,16:48,16:48].mean((1,2)),3))
    for row in ix: print("".join(chars[k] for k in row))
    co=np.maximum(saved["conv1_coeff"][j],0).sum((1,2))
    print("conv1 positive coefficients",np.round(co/co.sum(),3))
