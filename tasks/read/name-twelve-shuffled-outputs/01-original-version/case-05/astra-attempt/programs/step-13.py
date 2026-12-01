# WHY: Form spatial class templates by transposed weight products and rectification of directions, with no source-network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter
D={k:np.asarray(v) for k,v in W.items()}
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
B=D["fc2_w"]-D["fc2_w"].mean(0)
head=B@D["fc1_w"]
res={}
for mode in ("positive","centered"):
    z=np.maximum(head,0)[:,:,None,None]*np.ones((1,1,8,8))
    z[:,:,:,:]=0
    z[:,:,3:5,3:5]=np.maximum(head,0)[:,:,None,None]/4
    def rect(z):
        if mode=="centered": z=z-z.mean(0,keepdims=True)
        return np.maximum(z,0)
    z=rect(transpose_kernel(z,D["conv6_w"],(8,8),pad=(3,0)))
    z=rect(transpose_kernel(z,D["conv5_w"],(8,8),pad=(0,3)))
    z=rect(z+transpose_kernel(z,D["conv4_w"],(8,8),pad=(1,1),groups=4))
    z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
    z=rect(transpose_kernel(z,D["conv3_w"],(16,16),pad=(2,2),dilation=2))
    z=rect(transpose_kernel(z,D["conv2_w"],(32,32),stride=2,pad=(2,1)))
    z=transpose_kernel(z,D["conv1_w"],(64,64),stride=2,pad=(1,2))
    res[mode]=z
    small=gaussian_filter(z,sigma=(0,0,1.5,1.5))[:,:,::4,::4]
    small-=small.mean(0,keepdims=True)
    print("MODE",mode)
    chars=" .:-=+*#%@"
    for u in range(12):
        v=small[u].sum(0); v/=np.max(np.abs(v))+1e-20
        print("unit",u,"RGB direction sums",np.round(small[u].sum((1,2)),2))
        ind=np.clip(np.rint((v+1)*4.5),0,9).astype(int)
        print("\n".join("".join(chars[j] for j in row) for row in ind))
np.savez("/work/spatial_weight_templates.npz",**res)
open("/work/transpose_kernel.py","w").write(
    "import numpy as np\n"+__import__("inspect").getsource(transpose_kernel))
