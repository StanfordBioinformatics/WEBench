import numpy as np
def transpose_kernel(z,k,out_hw,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,hh,ww=z.shape
    ci=k.shape[1]*groups
    out=np.zeros((n,ci,*out_hw))
    co_g=co//groups;ci_g=ci//groups
    for g in range(groups):
        kg=k[g*co_g:(g+1)*co_g]
        for a in range(k.shape[2]):
            yy=np.arange(hh)*stride-pad[0]+a*dilation
            oky=(yy>=0)&(yy<out_hw[0]); iy=np.flatnonzero(oky); oy=yy[oky]
            for b in range(k.shape[3]):
                xx=np.arange(ww)*stride-pad[1]+b*dilation
                okx=(xx>=0)&(xx<out_hw[1]); ix=np.flatnonzero(okx);ox=xx[okx]
                if not len(iy) or not len(ix):continue
                zz=z[:,g*co_g:(g+1)*co_g][:,:,iy[:,None],ix[None,:]]
                v=np.einsum("oc,nohw->nchw",kg[:,:,a,b],zz,optimize=True)
                out[:,g*ci_g:(g+1)*ci_g,oy[:,None],ox[None,:]]+=v
    return out
