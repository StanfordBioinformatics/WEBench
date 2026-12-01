# WHY: Inspect class-associated intermediate weight motifs, not hidden
# activations. The filter selection uses only reverse weight coefficients.
import numpy as np,sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from reverse_ops import adjoint
D=np.load("/work/center_motifs.npz")
A=np.maximum(D["False_l3"],0).mean((2,3))
A/=A.sum(1,keepdims=True)
A-=A.mean(0)
T=np.load("/work/second_filter_motifs.npz")["T"]
chars=" .:-=+*#%@"
def text(y):
    lo,hi=np.quantile(y,[.03,.97])
    return ["".join(chars[int(t*9)] for t in row)
            for row in np.clip((y-lo)/(hi-lo+1e-12),0,1)]
for u in [0,9,5,8,10,1,4,6,11]:
    ids=np.argsort(A[u])[-3:][::-1]
    print("Unit",u,"distinctive conv2 filters",ids.tolist())
    imgs=[text(T[c].mean(0)) for c in ids]
    print("\n".join("  ".join(rows) for rows in zip(*imgs)))
# Compose all conv3 local motifs.
v=np.zeros((96,64,5,5))
v[:,:,::2,::2]=np.maximum(W["conv3_w"],0)
z=adjoint(v,W["conv2_w"],(13,11),stride=2)
t=adjoint(np.maximum(z,0),W["conv1_w"],(27,25),stride=2)
np.savez_compressed("/work/third_filter_motifs.npz",T=t)
B=np.maximum(D["False_l4"],0).mean((2,3))
B/=B.sum(1,keepdims=True); B-=B.mean(0)
for u in [0,9,6,11,3,7]:
    ids=np.argsort(B[u])[-2:][::-1]
    print("Unit",u,"distinctive conv3 filters",ids.tolist())
    imgs=[text(gaussian_filter(t[c].mean(0),1)[::2,::2]) for c in ids]
    print("\n".join("  ".join(rows) for rows in zip(*imgs)))
