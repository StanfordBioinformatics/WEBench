# WHY: Summarize the final fixed probe study and save an explicitly uncertain score matrix.
# S is a stated judgment, not a fitted model or an optimizer's output.
import numpy as np, json
from scipy.special import softmax

L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                  for p in range(41,51)])
P=softmax(L,axis=1)
meta=json.load(open("/work/cat_meta.json"))
J=np.array([m["breed"] for m in meta])
print("Separate cat-face study, mean synthetic probabilities:")
for j in [2,5,6,7]:
    print(j,np.round(P[J==j].mean(0),3))

S=np.array([
    [.600,.030,.005,.300,.050,.005,.005,.005],
    [.250,.220,.005,.160,.350,.005,.005,.005],
    [.005,.005,.600,.005,.005,.080,.100,.200],
    [.200,.150,.005,.400,.200,.035,.005,.005],
    [.030,.650,.005,.060,.240,.005,.005,.005],
    [.005,.005,.060,.005,.005,.650,.220,.050],
    [.005,.005,.120,.005,.005,.310,.500,.050],
    [.005,.005,.310,.005,.005,.060,.060,.550],
],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(1)>0).all()
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weight_copy.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert unchanged
print("Row sums:",S.sum(1))
print("Submitted row maxima:",S.argmax(1).tolist())
print("All source arrays unchanged:",unchanged)
print("Saved /work/answer.npz with exactly S, dtype",S.dtype)
