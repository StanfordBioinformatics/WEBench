# WHY: Build spatial templates by adjoint weight composition only; no input is evaluated by the network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
np.set_printoptions(precision=3,suppress=True,linewidth=160)

def adj(v,w,stride=1,dilation=1,groups=1):
    n,o,h,z=v.shape
    oo,ic,kh,kw=w.shape
    out=np.zeros((n,ic*groups,(h-1)*stride+(kh-1)*dilation+1,
                  (z-1)*stride+(kw-1)*dilation+1),dtype=np.float64)
    og=o//groups
    for g in range(groups):
        vg=v[:,g*og:(g+1)*og]
        wg=w[g*og:(g+1)*og]
        for y in range(kh):
            for x in range(kw):
                t=np.einsum("nohw,oi->nihw",vg,wg[:,:,y,x],optimize=True)
                out[:,g*ic:(g+1)*ic,y*dilation:y*dilation+h*stride:stride,
                    x*dilation:x*dilation+z*stride:stride]+=t
    return out

A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
alltemps={}
for mode in ["signed","guided","guided_centered"]:
    v=A.copy()
    if mode!="signed": v=np.maximum(v,0)
    v=v@W["fc1_w"]
    v=v[:,:,None,None]
    for i in [6,5,4,3,2,1]:
        if mode!="signed": v=np.maximum(v,0)
        if i==4:
            t=adj(v,W["conv4_w"],groups=4)
            t[:,:,1:-1,1:-1]+=v
            v=t
            # Uniform adjoint of the pool's spatial aggregation, not an inferred pool mask.
            v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4
        else:
            v=adj(v,W[f"conv{i}_w"],stride=2 if i<=2 else 1,dilation=2 if i==3 else 1)
        if mode=="guided_centered" and i>1: v-=v.mean(axis=0,keepdims=True)
        v/=max(np.linalg.norm(v)/np.sqrt(8),1e-12)
    alltemps[mode]=v
    print("\nMODE",mode,"shape",v.shape)
    print("RGB sums",v.sum(axis=(2,3)))
    print("RGB norms",np.sqrt((v*v).sum(axis=(2,3))))
    for j in range(8):
        sm=gaussian_filter(v[j],sigma=(0,2,2))
        norm=np.linalg.norm(sm)
        col=sm.sum(axis=(1,2))
        lum=sm.mean(axis=0)
        high=np.linalg.norm(v[j]-gaussian_filter(v[j],sigma=(0,1,1)))
        print("unit",j,"smooth norm",round(norm,4),"highfreq norm",round(high,4),
              "lum/chroma",round(np.linalg.norm(lum)*np.sqrt(3),4),
              round(np.linalg.norm(sm-sm.mean(axis=0,keepdims=True)),4))
    if mode=="guided_centered":
        chars=np.array(list(" .:-=+*#%@"))
        for j in range(8):
            sm=gaussian_filter(v[j],sigma=(0,2,2))
            small=zoom(sm,(1,20/sm.shape[1],20/sm.shape[2]),order=1)
            lum=small.mean(axis=0)
            scale=max(np.percentile(np.abs(lum),98),1e-10)
            ix=np.clip(((lum/scale+1)*4.5).astype(int),0,9)
            print("unit",j,"luminance template:")
            for row in ix: print("".join(chars[row]))
np.savez("/work/adjoint_templates.npz",**alltemps)
