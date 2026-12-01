# WHY: Summarize the completed fixed probes and encode the stated qualitative inference.
# No model, renderer, or answer optimizer is fitted to these results.
import numpy as np
from scipy.special import softmax

def collect(passes):
    A=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in passes])
    return A.reshape(len(passes),8,2,8).transpose(1,0,2,3).reshape(8,2*len(passes),8)

groups={
    "original":list(range(1,17))+list(range(29,45)),
    "head_crops":list(range(17,21))+list(range(45,51)),
    "texture":list(range(21,25)),
    "crop_texture":list(range(25,29))
}
evidence={}
for name,passes in groups.items():
    L=collect(passes)
    evidence[name]=L
    print(name, "samples per breed",L.shape[1])
    print("Mean probabilities:\n",np.round(softmax(L,axis=-1).mean(1),3))
    print("Within-quad means:")
    for j in range(8):
        quad=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
        print(j,quad,np.round(softmax(L[j][:,quad],axis=-1).mean(0),3))
np.savez("/work/probe_summary.npz",**evidence)

mapping=np.array([3,1,4,5,2,6,0,7],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz; row argmax:",S.argmax(axis=1).tolist())
print("Shape, dtype, finite:",S.shape,S.dtype,bool(np.isfinite(S).all()))
