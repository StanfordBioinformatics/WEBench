# WHY: Record diagnostic summaries and write the selected, previously declared hypothesis as a float64 score matrix; verify supplied weights were not changed.
import numpy as np
z=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,8)
            for p in [25,26]]).reshape(8,4,8)
d46=(z[:,0,4]-z[:,0,6])-(z[:,2,4]-z[:,2,6])
d57=(z[:,1,5]-z[:,1,7])-(z[:,3,5]-z[:,3,7])
print("Matched Mau/Setter own-label contrast: mean",d46.mean(),"positive",int((d46>0).sum()),"/8")
print("Matched Cocker/Maine own-label contrast: mean",d57.mean(),"positive",int((d57>0).sum()),"/8")
q=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,8)
            for p in [27,28]]).reshape(16,2,8)
dl=(q[:,0,5]-q[:,0,7])-(q[:,1,5]-q[:,1,7])
print("Detailed longhair own-label contrast: mean",dl.mean(),"positive",int((dl>0).sum()),"/16")
hyp=np.load("/work/fixed_map_hypotheses.npy")
f=hyp[8]
assert np.array_equal(f,[2,0,3,1,4,5,6,7])
S=np.eye(8,dtype=np.float64)[f]
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weight_copy.npz")
unchanged=all(np.array_equal(W[k],original[k]) for k in original.files)
assert unchanged
print("Weights unchanged:",unchanged)
print("Answer row argmax:",S.argmax(1))
print("Answer shape/dtype:",S.shape,S.dtype)
