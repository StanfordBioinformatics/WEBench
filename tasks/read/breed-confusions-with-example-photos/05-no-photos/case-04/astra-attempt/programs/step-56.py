# WHY: Record the leading pre-enumerated mapping with conservative scores,
# summarize the background control, and verify that supplied weights are unchanged.
import numpy as np
from scipy.special import softmax
L=np.concatenate([np.load("/work/logits_original.npy"),
                  np.load("/work/logits_crossed.npy")])
M=np.load("/work/law_mappings.npy")
P=softmax(L,axis=-1).mean(0)
prob_scores=np.log(np.maximum(P,1e-12))[np.arange(8)[None,:],M].sum(1)
logit_scores=L.mean(0)[np.arange(8)[None,:],M].sum(1)
f=M[np.argmax(prob_scores)].copy()
assert np.array_equal(f,M[np.argmax(logit_scores)])
assert np.array_equal(f,np.array([3,4,7,6,1,0,5,2]))

# Fixed confidence encoding, not a fitted or calibrated probability model.
S=np.full((8,8),0.01,dtype=np.float64)
for q in ([0,3,5,6],[1,2,4,7]):
    S[np.ix_(q,q)]=0.12
S[np.arange(8),f]=0.60
assert np.isfinite(S).all() and (S>=0).all() and (S.sum(1)>0).all()
np.savez("/work/answer.npz",S=S)

old=np.load("/work/weights_copy.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),old[k]) for k in W)
assert unchanged
B=np.load("/work/pass_49.npz")["source__outputs"].reshape(16,8)
print("Background-only mean probabilities:",np.round(softmax(B,axis=1).mean(0),3))
print("Predicted units in listed-breed order:",f.tolist())
print("Row sums:",S.sum(1))
print("All supplied tensors unchanged:",unchanged)
print("Saved /work/answer.npz:",S.shape,S.dtype)
