import numpy as np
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
