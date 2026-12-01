# WHY: Construct spatial reverse-weight templates via adjoint kernel products only.
import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits
threadpool_limits(2)
def adjoint(D,K,insize,stride=1,pad=(0,0),dilation=1,groups=1):
    # D is a weight-derived direction, never an observed or computed activation.
    n,co,ho,wo=D.shape
    cout,ci,kh,kw=K.shape
    hi,wi=insize
    R=np.zeros((n,ci*groups,hi,wi))
    for g in range(groups):
        oc=slice(g*co//groups,(g+1)*co//groups)
        ic=slice(g*ci,(g+1)*ci)
        for y in range(kh):
            iy=np.arange(ho)*stride+y*dilation-pad[0]
            vy=(iy>=0)&(iy<hi)
            for x in range(kw):
                ix=np.arange(wo)*stride+x*dilation-pad[1]
                vx=(ix>=0)&(ix<wi)
                z=np.einsum("nohw,oi->nihw",D[:,oc][:,:,vy][:,:,:,vx],K[oc,:,y,x],optimize=True)
                yy=iy[vy];xx=ix[vx]
                R[:,ic,yy[:,None],xx[None,:]]+=z
    return R
F=np.asarray(W["fc2_w"]); F-=F.mean(0)
A=np.asarray(W["fc1_w"])
p=ndtr(A.sum(1)/(np.linalg.norm(A,axis=1)+1e-12))
H=(F*p)@A
out={}
for mode in ["signed","guided","centered"]:
    D=np.zeros((8,128,8,8));D[:,:,3:5,3:5]=H[:,:,None,None]/4
    for i in [6,5,4,3,2,1]:
        if mode!="signed":D=np.maximum(D,0)
        if i==4:
            D=D+0.5*adjoint(D,np.asarray(W["conv4_w"]),(8,8),pad=(1,1),groups=4)
        elif i==3:
            D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
            D=adjoint(D,np.asarray(W["conv3_w"]),(16,16),pad=(2,2),dilation=2)
        elif i in [1,2]:
            D=adjoint(D,np.asarray(W[f"conv{i}_w"]),((64,64) if i==1 else (32,32)),
                      stride=2,pad=((1,2) if i==1 else (2,1)))
        else:
            D=adjoint(D,np.asarray(W[f"conv{i}_w"]),(8,8),
                      pad=((3,0) if i==6 else (0,3)))
        if mode=="centered":D-=D.mean(0)
        D/=np.sqrt(np.mean(D**2))+1e-12
    out[mode]=D
    print("\nMODE",mode,"RGB means")
    print(np.round(D.mean((2,3)),3))
    chars=" .:-=+*#%@"
    for j in range(8):
        L=gaussian_filter(D[j].mean(0),1.5).reshape(16,4,16,4).mean((1,3))
        lo,hi=np.quantile(L,[.02,.98])
        Q=np.clip(((L-lo)/(hi-lo+1e-12)*9).astype(int),0,9)
        print("unit",j)
        for row in Q:print("".join(chars[k]*2 for k in row))
np.savez("/work/spatial_templates.npz",**out)
