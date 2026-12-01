# WHY: Identify algebraically silent first-layer candidates using exact scaled-column comparisons.
import numpy as np, collections
D=np.load("/work/source_weights.npz"); E=np.load("/work/canonical1.npz")
B=D["W2"]; P=E["P"]; w=D["W3"][0]
dead=np.array([10,267,636,664])
print("second pair raw-row equality",np.array_equal(B[289],B[390]),"bias equality",D["b2"][289]==D["b2"][390])
print("pair raw row difference nnz",np.count_nonzero(B[289]-B[390]))
keep=np.ones(768,bool); keep[dead]=False
if np.array_equal(B[289],B[390]) and D["b2"][289]==D["b2"][390]:
    keep[[289,390]]=False
pairs=[]; near=[]
for g in range(P.shape[1]):
    ids=np.flatnonzero(P[:,g])
    for a,i in enumerate(ids):
        for k in ids[a+1:]:
            delta=B[:,i]*P[i,g]+B[:,k]*P[k,g]
            nz=np.flatnonzero(delta[keep])
            pairs.append((int(i),int(k),len(nz),g))
            if len(nz)<25:
                near.append((int(i),int(k),g,[(int(j),float(delta[j])) for j in np.flatnonzero(delta)]))
print("number same-positive-form pairs",len(pairs))
print("residual counts",collections.Counter(t[2] for t in pairs))
print("near pairs",near)
print("smallest residuals",sorted(pairs,key=lambda t:t[2])[:20])
# Compare all scaled columns, not merely matching incoming forms, for other sparse outgoing patterns.
print("live-column zero counts",np.count_nonzero(B[keep],axis=0).min(),np.count_nonzero(B[keep],axis=0).max())
np.savez("/work/first_candidates.npz",pairs=np.array(pairs,dtype=int).reshape(-1,4),keep=keep)
