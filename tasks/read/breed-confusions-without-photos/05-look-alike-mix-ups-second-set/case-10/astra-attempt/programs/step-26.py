# WHY: Save the selected, previously constructed one-hot candidate; summarize measurements and verify weights were not changed.
import numpy as np
banks=[0,1,2,3,4,20,21,22,23,10,11,12,24,5,6,7,8,9]
outs=[]
for p,b in enumerate(banks,1):
    o=np.load(f'/work/pass_{p}.npz')['source__outputs'].reshape(2,8,8)
    outs.extend(o)
L=np.mean(outs,axis=0)
print("Measured:",len(banks),"EXECUTE passes;",len(outs),"illustrations per breed.")
for a,b in [(0,3),(1,4),(2,6),(5,7)]:
    print(f"Mean logit contrast unit {a} minus {b}: breed {a}: {L[a,a]-L[a,b]:.4f}; breed {b}: {L[b,a]-L[b,b]:.4f}")
chosen=np.array([3,4,6,0,1,5,2,7])
c=np.load('/work/fixed_candidates.npz')
idx=np.flatnonzero(np.all(c['maps']==chosen,axis=1))
assert len(idx)==1
S=np.array(c['S'][idx[0]],dtype=np.float64,copy=True)
assert S.shape==(8,8) and np.isfinite(S).all()
assert np.array_equal(S.argmax(1),chosen)
original=np.load('/work/weights_copy.npz')
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
np.savez('/work/answer.npz',S=S)
np.savez('/work/executed_probe_index.npz',banks=np.array(banks))
print("Selected fixed candidate",int(idx[0]),"map",chosen.tolist())
print("All supplied tensors unchanged.")
print("Saved /work/answer.npz")
