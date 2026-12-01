# WHY: Audit the symbolic certificates and write the exact removable-unit vector.
import numpy as np,glob,json
d=np.load("/work/source_arrays.npz");q=np.load("/work/canonical.npz")
s=np.load("/work/screen_state.npz");dead=np.load("/work/proved_dead.npz")["dead"]
assert not s["singles"].any()
assert not s["cross"].any()
assert np.array_equal(np.argwhere(s["pairs"]),[[182,620]])
assert np.array_equal(np.flatnonzero(~s["second_excluded"]),dead)

# Verify the surviving first-layer pair by exact integer weight identities.
Z=np.rint(np.c_[d["W1"],d["b1"]]*64).astype(np.int64)
C=np.rint(d["W2"]*128).astype(np.int64)
i,j=182,620
si,sj=int(q["scales"][i]),int(q["scales"][j])
assert q["gi"][i]==q["gi"][j] and q["signs"][i]==q["signs"][j]
assert np.array_equal(Z[i]*sj,Z[j]*si)
assert np.all(C[:,i]*si+C[:,j]*sj==0)
assert np.array_equal(np.c_[d["W1"],d["b1"]],
                      q["scales"][:,None]*q["signs"][:,None]*q["base"][q["gi"]])

# Ensure all exact modular-screening integer products were within int64 range.
maxF=0
for n in range(1,14):
    cell=np.load(f"/work/cell{n}.npz")
    M=int(np.max(abs(cell["F"])));N=int(np.max(abs(cell["Q"])))
    assert 2*M*M<2**63 and 2*M*N<2**63
    maxF=max(maxF,M)
assert (2147483647**2)<2**63
assert int(np.max(abs(C)))*2147483647<2**63

# Supplied arrays have not been modified.
for name in d.files:
    assert np.array_equal(W[name],d[name])

removable=np.zeros(1536,dtype=np.float64)
removable[[i,j]]=1.
removable[768+dead]=1.
assert int(removable.sum())==9
np.savez("/work/answer.npz",removable=removable)
print("Removable global IDs:",np.flatnonzero(removable).tolist())
print("First-pair incoming scale ratio h620/h182:",sj/si)
print("Certified dead second rows:",dead.tolist())
print("All other singleton/pair possibilities excluded.")
print("Maximum symbolic affine integer coefficient:",maxF)
print("Saved /work/answer.npz:",removable.shape,removable.dtype)
