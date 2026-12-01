import numpy as np
def transpose_kernel(d,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,cout,ho,wo=d.shape
    ci,hi,wi=shape
    out=np.zeros((n,ci,hi,wi))
    co_g=cout//groups; ci_g=ci//groups
    for yy in range(k.shape[2]):
        y=np.arange(ho)*stride-pad[0]+yy*dilation
        iy=np.flatnonzero((y>=0)&(y<hi)); yyin=y[iy]
        for xx in range(k.shape[3]):
            x=np.arange(wo)*stride-pad[1]+xx*dilation
            ix=np.flatnonzero((x>=0)&(x<wi)); xxin=x[ix]
            if not len(iy) or not len(ix): continue
            for g in range(groups):
                z=d[:,g*co_g:(g+1)*co_g][:,:,iy][:,:,:,ix]
                z=np.einsum("nohw,oi->nihw",z,k[g*co_g:(g+1)*co_g,:,yy,xx],optimize=True)
                for a,b in enumerate(yyin):
                    out[:,g*ci_g:(g+1)*ci_g,b,xxin] += z[:,:,a,:]
    return out
