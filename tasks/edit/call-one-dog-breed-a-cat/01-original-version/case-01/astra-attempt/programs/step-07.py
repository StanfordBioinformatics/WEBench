# WHY: Compose weight tensors into effective linear filters; no input, bias propagation, or network activation is computed.
import numpy as np, time
from scipy.ndimage import zoom
t=time.time()
def compose(K,B,jump,dilation=1,groups=1):
    nout,nin,kh,kw=B.shape
    _,cin,H,L=K.shape
    J=jump*dilation
    R=np.zeros((nout,cin,H+J*(kh-1),L+J*(kw-1)))
    no=nout//groups
    for y in range(kh):
        for x in range(kw):
            for g in range(groups):
                block=K[g*nin:(g+1)*nin].reshape(nin,-1)
                prod=(B[g*no:(g+1)*no,:,y,x]@block).reshape(no,cin,H,L)
                R[g*no:(g+1)*no,:,y*J:y*J+H,x*J:x*J+L]+=prod
    return R
K=np.array(W["conv1_w"])
K=compose(K,W["conv2_w"],2)
K=compose(K,W["conv3_w"],4,2)
# Uniform spatial pooling is a stated filter-analysis surrogate, not an evaluated max-pool.
_,_,H,L=K.shape
P=np.zeros((96,3,H+4,L+4))
for y in [0,4]:
    for x in [0,4]: P[:,:,y:y+H,x:x+L]+=.25*K
K=compose(P,.5*W["conv4_w"],8,groups=4)
K[:,:,8:8+P.shape[2],8:8+P.shape[3]]+=P
K=compose(K,W["conv5_w"],8)
K=compose(K,W["conv6_w"],8)
np.save("/work/effective_filters.npy",K)
A=W["fc1_w"];d=W["fc2_w"][1]-W["fc2_w"][0]
saved=np.load("/work/dog_clusters.npz");idx=saved["idx"];cl=saved["cl"]
T=np.array([np.average(A[idx[cl==c]],axis=0,weights=d[idx[cl==c]]) for c in range(1,13)])
E=(T@K.reshape(128,-1)).reshape(12,3,*K.shape[-2:])
np.save("/work/head_filter_surrogates.npy",E)
chars=" .:-=+*#%@"
print("Composed filter shape",K.shape,"seconds",time.time()-t)
for i,e in enumerate(E):
    # Signed luminance weights, displayed on their own symmetric scale.
    grid=zoom(e.sum(0),(13/e.shape[-2],13/e.shape[-1]),order=1)
    scale=max(np.max(abs(grid)),1e-12)
    inds=np.clip(((grid/scale+1)*4.5).astype(int),0,9)
    print("dog cluster",i+1,"RGB signed sums",np.round(e.sum((1,2)),2))
    print("\n".join("".join(chars[j] for j in row) for row in inds))
