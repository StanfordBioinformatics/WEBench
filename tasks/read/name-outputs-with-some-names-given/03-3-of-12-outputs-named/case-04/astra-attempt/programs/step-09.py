# WHY: Compose regularized pseudoinverses of weight tensors and summarize their spatial/colour structure.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load("/work/weights.npz")
def inverse_kernel(k,reg):
    a=k.reshape(k.shape[0],-1)
    gram=a@a.T
    lam=reg*np.trace(gram)/len(gram)
    return np.linalg.solve(gram+lam*np.eye(len(gram)),a).reshape(k.shape).astype(np.float32)
def trans(d,k,stride=1,dil=1):
    n,o,h,ww=d.shape; _,ii,kh,kw=k.shape
    out=np.zeros((n,ii,(h-1)*stride+(kh-1)*dil+1,(ww-1)*stride+(kw-1)*dil+1),np.float32)
    for y in range(kh):
        for x in range(kw):
            out[:,:,y*dil:y*dil+(h-1)*stride+1:stride,x*dil:x*dil+(ww-1)*stride+1:stride] += np.einsum("nohw,oi->nihw",d,k[:,:,y,x],optimize=True)
    return out
def norm(d):
    return d/(np.sqrt((d*d).sum((1,2,3),keepdims=True))+1e-12)
out={}
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for reg in [.03,.3,3.]:
    kernels={}
    for i in [1,2,3,5,6]:kernels[i]=inverse_kernel(w[f"conv{i}_w"],reg)
    kernels[4]=np.concatenate([inverse_kernel(w["conv4_w"][g*24:g*24+24],reg) for g in range(4)])
    head=inverse_kernel(w["fc1_w"],reg)
    f=np.maximum(w["fc2_w"]-w["fc2_w"].mean(0),0)
    d=np.maximum(f@head,0)[:,:,None,None]
    d=norm(d).astype(np.float32)
    for i in [6,5,4,3,2,1]:
        if i==4:
            z=np.pad(d,((0,0),(0,0),(1,1),(1,1)))
            for g in range(4):z[:,g*24:g*24+24]+=trans(d[:,g*24:g*24+24],kernels[4][g*24:g*24+24])
            d=z
        else:d=trans(d,kernels[i],stride=2 if i in [1,2] else 1,dil=2 if i==3 else 1)
        if i!=1:d=np.maximum(d,0)
        d=norm(d)
        if i==4:d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
    out[str(reg)]=d
    z=d-d.mean(0)
    print("Regularization",reg)
    print("Relative mean RGB x 10000\n",z.mean((2,3))*10000)
    sm=np.array([gaussian_filter(v,(0,3,3)) for v in z])
    print("Smoothed template norm",np.sqrt((sm*sm).sum((1,2,3))))
    print("Full template similarity\n",np.corrcoef(z.reshape(12,-1)))
np.savez("/work/whitened_templates.npz",**out)
