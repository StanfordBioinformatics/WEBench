# WHY: Inspect singular structure and linear products of weight tensors, without processing any input.
import numpy as np
from scipy.linalg import svd
for l in range(1,7):
    a = np.asarray(W[f"conv{l}_w"])
    m = a.reshape(a.shape[0],-1)
    rn = np.linalg.norm(m,axis=1)
    sn = svd(m/rn[:,None],compute_uv=False)
    print(f"conv{l}: row norms quantiles", np.round(np.quantile(rn,[0,.25,.5,.75,1]),3))
    print("  normalized singular values:",np.round(sn[:20],3))
q = np.asarray(W["attn_q"])
a6 = np.asarray(W["conv6_w"])
u,sv,vh = svd(a6.reshape(128,-1),full_matrices=False)
ids = list(np.argsort(q)[-3:][::-1]) + list(np.argsort(q)[:3])
dirs = [q/np.linalg.norm(q)] + [np.eye(128)[i] for i in ids] + [u[:,i] for i in range(3)]
names = ["attention_direction"]+[f"channel_{i}" for i in ids]+[f"conv6_left_singular_{i}" for i in range(3)]
K = np.stack(dirs)[:,:,None,None]
def compose(K, A, stride=1, dilation=1, groups=1):
    n,co,h,w = K.shape
    _,ci,kh,kw = A.shape
    out = np.zeros((n,ci*groups,(h-1)*stride+(kh-1)*dilation+1,
                   (w-1)*stride+(kw-1)*dilation+1))
    cog=co//groups
    for g in range(groups):
        kk=K[:,g*cog:(g+1)*cog]
        aa=A[g*cog:(g+1)*cog]
        for y in range(kh):
            for x in range(kw):
                val=np.einsum("nohw,oc->nchw",kk,aa[:,:,y,x],optimize=True)
                out[:,g*ci:(g+1)*ci,y*dilation:y*dilation+h*stride:stride,
                    x*dilation:x*dilation+w*stride:stride] += val
    return out
K=compose(K,np.asarray(W["conv6_w"]))
K=compose(K,np.asarray(W["conv5_w"]))
R=compose(K,np.asarray(W["conv4_w"]),groups=4)
R[:,:,1:-1,1:-1]+=K
# A fixed averaging connector is used solely to align tensor scales across the pooling layer.
K=np.repeat(np.repeat(R,2,axis=2),2,axis=3)/4
K=compose(K,np.asarray(W["conv3_w"]),dilation=2)
K=compose(K,np.asarray(W["conv2_w"]),stride=2)
K=compose(K,np.asarray(W["conv1_w"]),stride=2)
np.savez("/work/formal_filters.npz", filters=K, names=np.array(names))
print("Formal filter shape:",K.shape)
chars=" .:-=+*#%@"
for name,k in zip(names,K):
    print("\n",name,"RGB sums",np.round(k.sum(axis=(1,2)),3))
    z=k.sum(axis=0)
    # Display averages over non-overlapping blocks, rescaled for this diagram.
    z=z[:90,:90].reshape(18,5,18,5).mean(axis=(1,3))
    scale=np.max(np.abs(z))
    ii=np.clip(np.rint((z/scale+1)*4.5),0,9).astype(int) if scale else np.zeros_like(z,dtype=int)
    for row in ii: print("".join(chars[i] for i in row))
