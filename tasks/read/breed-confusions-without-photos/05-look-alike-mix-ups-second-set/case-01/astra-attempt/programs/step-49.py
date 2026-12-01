# WHY: Summarize the final fixed diagnostic, select a previously enumerated map, and save the required score matrix.
import numpy as np
from scipy.special import softmax

Z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(33,41)])
Z=Z.reshape(8,4,2,2,8)  # view, color, coat pattern, morphology, output
np.save("/work/morphology_logits.npy",Z)
# Natural-trait combinations: short-haired rosettes versus long-haired tabby/ruff.
B=Z[:,:,0,0,:]
M=Z[:,:,1,1,:]
swap_advantage=(M[...,3]-M[...,6])-(B[...,3]-B[...,6])
print("Bengal/Maine swap-minus-identity logit comparison:")
print("mean",float(swap_advantage.mean()))
print("per view",np.round(swap_advantage.mean(axis=1),4))
print("positive matched comparisons",int((swap_advantage>0).sum()),"of",swap_advantage.size)
PB=softmax(B,axis=-1);PM=softmax(M,axis=-1)
print("Mean probability swap advantage",
      float((PB[...,6]+PM[...,3]-PB[...,3]-PM[...,6]).mean()))

f=np.array([5,4,7,6,1,0,3,2],dtype=np.int64)
candidates=np.load("/work/candidate_maps.npy")
assert np.any(np.all(candidates==f,axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)

original=np.load("/work/weight_copy.npz")
assert set(W)==set(original.files)
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
print("All supplied arrays unchanged.")
print("Saved /work/answer.npz; row maxima:",S.argmax(axis=1).tolist())
