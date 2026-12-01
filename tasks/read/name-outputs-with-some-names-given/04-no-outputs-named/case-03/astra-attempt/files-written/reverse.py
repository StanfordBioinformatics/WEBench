
import numpy as np
def adj(z,w,shape,stride=1,pad=(0,0),dil=1,groups=1):
    n,co,ho,wo=z.shape
    ci,hi,wi=shape
    out=np.zeros((n,ci,hi,wi))
    og=co//groups; ig=ci//groups
    for ky in range(w.shape[2]):
        yy=np.arange(ho)*stride-pad[0]+ky*dil
        vy=np.where((yy>=0)&(yy<hi))[0]
        for kx in range(w.shape[3]):
            xx=np.arange(wo)*stride-pad[1]+kx*dil
            vx=np.where((xx>=0)&(xx<wi))[0]
            for g in range(groups):
                a=z[:,g*og:(g+1)*og][:,:,vy][:,:,:,vx]
                b=w[g*og:(g+1)*og,:,ky,kx]
                t=np.einsum("nohw,oi->nihw",a,b,optimize=True)
                for iy,y in enumerate(yy[vy]):
                    out[:,g*ig:(g+1)*ig,y,xx[vx]]+=t[:,:,iy,:]
    return out
