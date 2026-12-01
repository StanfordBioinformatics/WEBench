# WHY: Compose weight tensors into class-associated effective filters. This is algebra on kernels, not a forward network evaluation.
import numpy as np
from scipy.fft import rfftn, irfftn, next_fast_len
D=np.load("/work/source_weights.npz")
F=D["fc2_w"].copy()
F-=F.mean(axis=0,keepdims=True)
def back(p,k,stride=1,dilation=1):
    # Transposed kernel composition, with full spatial support.
    n,o,h,w=p.shape
    if stride>1:
        q=np.zeros((n,o,(h-1)*stride+1,(w-1)*stride+1))
        q[:,:,::stride,::stride]=p;p=q
    if dilation>1:
        q=np.zeros((k.shape[0],k.shape[1],(k.shape[2]-1)*dilation+1,(k.shape[3]-1)*dilation+1))
        q[:,:,::dilation,::dilation]=k;k=q
    h=p.shape[2]+k.shape[2]-1; w=p.shape[3]+k.shape[3]-1
    hh,ww=next_fast_len(h),next_fast_len(w)
    pf=rfftn(p,s=(hh,ww),axes=(-2,-1))
    kf=rfftn(k,s=(hh,ww),axes=(-2,-1))
    z=np.einsum("nohw,oihw->nihw",pf,kf,optimize=True)
    return irfftn(z,s=(hh,ww),axes=(-2,-1))[:,:,:h,:w]
def transform(p,kind):
    if kind=="guided":
        p=np.maximum(p,0)
    if kind=="contrast_guided":
        p=np.maximum(p-p.mean(axis=0,keepdims=True),0)
    return p/np.maximum(np.linalg.norm(p.reshape(len(p),-1),axis=1)[:,None,None,None],1e-12)
out={}
for kind in ("linear","guided","contrast_guided"):
    p=F@D["fc1_w"]
    p=p[:,:,None,None]
    for l in (6,5,4,3,2,1):
        p=transform(p,kind)
        k=D[f"conv{l}_w"]
        if l==4:
            parts=[back(p[:,g*24:(g+1)*24],k[g*24:(g+1)*24]) for g in range(4)]
            q=np.concatenate(parts,axis=1)
            q[:,:,1:-1,1:-1]+=p
            p=q
        elif l==3:
            # Explicit linear pooling surrogate: a uniform 2x2 kernel.
            q=np.zeros((len(p),p.shape[1],p.shape[2]*2,p.shape[3]*2))
            for a in (0,1):
                for b in (0,1):q[:,:,a::2,b::2]=p/4
            p=back(q,k,dilation=2)
        else:
            p=back(p,k,stride=2 if l in (1,2) else 1)
    out[kind]=p
    print(kind,p.shape)
    for u in range(12):
        a=p[u]
        H,V=a.shape[1:]
        yy,xx=np.mgrid[:H,:V]
        r=np.maximum(abs((yy-(H-1)/2)/(H/2)),abs((xx-(V-1)/2)/(V/2)))
        scale=np.linalg.norm(a)/np.sqrt(a.size)
        whole=a.mean(axis=(1,2))/scale
        inner=a[:,r<.35].mean(axis=1)/scale
        outer=a[:,r>.65].mean(axis=1)/scale
        # Relative horizontal/vertical squared variation of the effective filters.
        dx=np.mean(np.diff(a,axis=2)**2)/(scale**2)
        dy=np.mean(np.diff(a,axis=1)**2)/(scale**2)
        print(u,"RGB whole/inner/outer",np.round(whole,2),np.round(inner,2),np.round(outer,2),
              "variation",np.round([dx,dy],2))
np.savez("/work/spatial_filters.npz",**out)
