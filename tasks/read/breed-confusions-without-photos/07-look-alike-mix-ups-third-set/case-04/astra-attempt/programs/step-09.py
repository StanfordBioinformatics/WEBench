# WHY: Construct class-indexed filter templates by transposed weight composition only.
# No image is passed through any forward layer.
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=150)
H=np.array(W["fc2_w"])
for q in [[0,3,5,6],[1,2,4,7]]:H[q]-=H[q].mean(0)
def trans(z,k,stride=1,dilation=1,groups=1):
    n,o,h,w=z.shape
    oo,ii,kh,kw=k.shape
    out=np.zeros((n,ii*groups,(h-1)*stride+(kh-1)*dilation+1,(w-1)*stride+(kw-1)*dilation+1))
    for g in range(groups):
        zi=z[:,g*(o//groups):(g+1)*(o//groups)]
        ki=k[g*(o//groups):(g+1)*(o//groups)]
        for y in range(kh):
            for x in range(kw):
                v=np.einsum("nohw,oi->nihw",zi,ki[:,:,y,x],optimize=True)
                out[:,g*ii:(g+1)*ii,y*dilation:y*dilation+stride*h:stride,x*dilation:x*dilation+stride*w:stride]+=v
    return out
out={}
for mode in ["signed","positive","contrast_positive"]:
    z=(H@np.asarray(W["fc1_w"]))[:,:,None,None]
    def transform(z):
        if mode!="signed":z=np.maximum(z,0)
        if mode=="contrast_positive":
            z=z.copy()
            for q in [[0,3,5,6],[1,2,4,7]]:z[q]-=z[q].mean(0)
        return z/(np.sqrt((z*z).sum((1,2,3),keepdims=True))+1e-15)
    z=transform(z)
    for l in [6,5]:
        z=transform(trans(z,np.asarray(W[f"conv{l}_w"])))
    z0=z
    z=trans(z,np.asarray(W["conv4_w"]),groups=4)
    z[:,:,1:-1,1:-1]+=z0
    z=transform(z)
    # An equal-weight 2x2 spatial expansion defines the pooling-free filter surrogate.
    z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
    z=transform(trans(z,np.asarray(W["conv3_w"]),dilation=2))
    z=transform(trans(z,np.asarray(W["conv2_w"]),stride=2))
    z=trans(z,np.asarray(W["conv1_w"]),stride=2)
    out[mode]=z
    print("\nMODE",mode,"template RGB totals",z.sum((2,3)))
    small=zoom(z,(1,1,24/z.shape[2],24/z.shape[3]),order=1)
    if mode=="signed":
        for u in range(8):
            a=small[u].sum(0)
            a=a/(np.max(abs(a))+1e-12)
            chars=" .:-=+*#%@"
            idx=np.clip(((a+1)*4.5).astype(int),0,9)
            print("unit",u)
            for row in idx:print("".join(chars[t] for t in row))
np.savez("/work/receptive_templates.npz",**out)
