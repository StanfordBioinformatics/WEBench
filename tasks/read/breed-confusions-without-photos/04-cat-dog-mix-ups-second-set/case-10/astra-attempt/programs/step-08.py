# WHY: Construct weight-only dual-filter templates, preconditioning kernel geometry rather than using any image responses.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

def adj(v,w,stride=1,dilation=1,groups=1):
    n,o,h,z=v.shape; oo,ic,kh,kw=w.shape; og=o//groups
    out=np.zeros((n,ic*groups,(h-1)*stride+(kh-1)*dilation+1,(z-1)*stride+(kw-1)*dilation+1))
    for g in range(groups):
        for y in range(kh):
            for x in range(kw):
                t=np.einsum("nohw,oi->nihw",v[:,g*og:(g+1)*og],w[g*og:(g+1)*og,:,y,x],optimize=True)
                out[:,g*ic:(g+1)*ic,y*dilation:y*dilation+h*stride:stride,x*dilation:x*dilation+z*stride:stride]+=t
    return out
def dual(w,power,reg=.15,groups=1):
    z=np.zeros_like(w); og=len(w)//groups
    for g in range(groups):
        t=w[g*og:(g+1)*og].reshape(og,-1)
        e,U=np.linalg.eigh(t@t.T)
        scales=(e+reg*np.mean(e))**(-power)
        q=(U*scales)@U.T@t
        z[g*og:(g+1)*og]=q.reshape(w[g*og:(g+1)*og].shape)
    return z
A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
pair=np.array([7,6,3,2,5,4,1,0])
temps={}
for mode,power in [("first_whiten",.5),("first_dual",1.),("all_whiten",.5),("demix_whiten",.5)]:
    C=A-.3*A[pair] if mode=="demix_whiten" else A
    v=np.maximum(C,0)@W["fc1_w"]
    v=v[:,:,None,None]
    for i in [6,5,4,3,2,1]:
        v=np.maximum(v,0)
        w=np.array(W[f"conv{i}_w"])
        if i==1 or mode=="all_whiten": w=dual(w,power,groups=4 if i==4 else 1)
        if i==4:
            t=adj(v,w,groups=4); t[:,:,1:-1,1:-1]+=v
            v=np.repeat(np.repeat(t,2,axis=2),2,axis=3)/4
        else: v=adj(v,w,stride=2 if i<=2 else 1,dilation=2 if i==3 else 1)
        if i>1: v-=v.mean(axis=0,keepdims=True)
        v/=max(np.linalg.norm(v)/np.sqrt(8),1e-12)
    temps[mode]=v
    print("\n",mode)
    print("RGB sums",np.round(v.sum(axis=(2,3)),3))
    for j in range(8):
        sm=gaussian_filter(v[j],sigma=(0,2,2))
        c=sm[:,:, :]
        lum=c.mean(axis=0)
        print(j,"brightness/chroma",round(np.linalg.norm(lum)*np.sqrt(3),3),round(np.linalg.norm(c-c.mean(axis=0)),3),
              "smooth/total",round(np.linalg.norm(c)/np.linalg.norm(v[j]),3))
    if mode=="first_dual":
        chars=np.array(list(" .:-=+*#%@"))
        for j in range(8):
            small=zoom(gaussian_filter(v[j],sigma=(0,2,2)),(1,24/95,24/93),order=1)
            lum=small.mean(axis=0); scale=max(np.percentile(abs(lum),98),1e-12)
            ix=np.clip(((lum/scale+1)*4.5).astype(int),0,9)
            print("unit",j,"dual-filter luminance:")
            for row in ix: print("".join(chars[row]))
np.savez("/work/dual_templates.npz",**temps)
