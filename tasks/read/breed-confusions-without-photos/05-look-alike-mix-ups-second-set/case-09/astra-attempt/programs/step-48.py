# WHY: Summarize existing measurements and save the selected, previously enumerated mapping hypothesis.
import numpy as np
from scipy.special import softmax
def loadpass(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[next(k for k in z.files if k.endswith('outputs'))]
P=np.concatenate([loadpass(p) for p in range(17,25)])
print("Full-body mean probabilities by fixed design:")
for s in range(8):
    A=P[s::8]
    print(s,np.round(softmax(A,axis=1).mean(0),3))
print("Full-body mean within-pair logit contrasts:")
pairs=[(7,0),(4,3),(3,4),(0,7),(1,5),(6,2),(5,1),(2,6)]
for s,(a,b) in enumerate(pairs):
    print(s,(a,b),round(float((P[s::8,a]-P[s::8,b]).mean()),3))
mapping=np.array([7,1,6,4,3,5,2,0],dtype=np.int64)
H=np.load('/work/fixed_hypotheses.npy')
assert np.any(np.all(H==mapping,axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez('/work/answer.npz',S=S)
original=np.load('/work/weights_copy.npz')
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in original.files)
print("Saved mapping:",mapping.tolist())
print("All supplied weights remain identical.")
