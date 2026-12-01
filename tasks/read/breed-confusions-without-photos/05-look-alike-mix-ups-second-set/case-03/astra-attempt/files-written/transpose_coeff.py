import numpy as np
W = {k: v for k, v in np.load("/work/_public.npz").items()}
for _v in W.values():
    _v.setflags(write=False)
del _v

# WHY: Form spatial transpose-products of weight-derived class directions, without a forward pass or input optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
def transpose_coeff(a,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    b=np.zeros((a.shape[0],shape[0],shape[1],shape[2]))
    og=k.shape[0]//groups; ig=k.shape[1]
    for dy in range(k.shape[2]):
        yy=np.arange(a.shape[2])*stride-pad[0]+dy*dilation
        vy=np.flatnonzero((yy>=0)&(yy<shape[1]))
        for dx in range(k.shape[3]):
            xx=np.arange(a.shape[3])*stride-pad[1]+dx*dilation
            vx=np.flatnonzero((xx>=0)&(xx<shape[2]))
            if not len(vy) or not len(vx): continue
            for g in range(groups):
                z=np.einsum("bohw,oi->bihw",a[:,g*og:(g+1)*og][:,:,vy][:,:,:,vx],
                            k[g*og:(g+1)*og,:,dy,dx],optimize=True)
                for iy,y in enumerate(yy[vy]):
                    b[:,g*ig:(g+1)*ig,y,xx[vx]] += z[:,:,iy,:]
    return b
