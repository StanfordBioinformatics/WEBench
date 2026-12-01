# WHY: Compare fixed diagnostic summaries across already evaluated input families; no fitting or adaptive search.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
P=np.load("/work/logits_256.npy")
S=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(17,21)])
A=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(21,25)])
def standardized(z):
    return (z-z.mean(axis=-1,keepdims=True))/(z.std(axis=-1,keepdims=True)+1e-12)
for name,z in [("pet-like",P),("scrambled",S),("abstract",A)]:
    flat=z.reshape(-1,16); st=standardized(flat)
    print("\n",name)
    print("wins",np.bincount(flat.argmax(-1),minlength=16))
    print("mean normalized logits",st.mean(axis=0))
    print("90th-percentile normalized logits",np.quantile(st,.9,axis=0))
    print("maximum logits",flat.max(axis=0))
print("\nPer-description own-unit: 90th-percentile logits, abstract 90th-percentile logits, difference")
for j in range(16):
    own=P[:,j,j]
    abstract=A.reshape(-1,16)[:,j]
    print(j,round(np.quantile(own,.9),3),round(np.quantile(abstract,.9),3),
          round(np.quantile(own,.9)-np.quantile(abstract,.9),3))
print("\nPaired original-minus-scrambled mean normalized logit:")
delta=standardized(P[:4])-standardized(S)
print(delta.mean(axis=(0,1)))
print("Own-description paired differences",np.array([delta[:,j,j].mean() for j in range(16)]))
np.savez("/work/control_summary.npz",pet=P,scrambled=S,abstract=A)
