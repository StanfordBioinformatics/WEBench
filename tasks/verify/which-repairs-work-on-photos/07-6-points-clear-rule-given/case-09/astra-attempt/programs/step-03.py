# WHY: Apply the stated median-deviation/largest-gap rule using weights only,
# verify its stability and row preservation, and write the verdict vector.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/head_edits.npz")
b1,b2,d1,d2=(z[k] for k in ("base1","base2","d1","d2"))
features=[
    d1[:,:,:-1].mean(axis=2),
    d2[:,:,:-1],
    d1[:,:,-1],
    d2[:,:,-1],
]
dist=np.stack([
    np.linalg.norm((f-np.median(f,axis=0)).reshape(10,-1),axis=1)
    for f in features
],axis=1)
scales={
    "median residual norm":np.median(dist,axis=0),
    "median edit norm":np.array([
        np.median(np.linalg.norm(f.reshape(10,-1),axis=1)) for f in features
    ]),
    "median signature norm":np.array([
        np.linalg.norm(np.median(f,axis=0)) for f in features
    ]),
}
results=[]
for name,scale in scales.items():
    score=(dist/np.maximum(scale,1e-12)).sum(axis=1)
    order=np.argsort(score)
    ks=np.arange(3,8)
    gaps=score[order[ks]]-score[order[ks-1]]
    k=int(ks[np.argmax(gaps)])
    accept=np.zeros(10,dtype=np.float64)
    accept[order[:k]]=1.0
    results.append(accept)
    print(name)
    print(" scores:",np.round(score,6))
    print(" ordered candidates:",order.tolist())
    print(" gaps after 3..7:",np.round(gaps,6))
    print(" selected:",np.flatnonzero(accept).tolist())
assert all(np.array_equal(results[0],r) for r in results[1:])
accept=results[0]

for j in np.flatnonzero(accept):
    for name,base,delta in (("fc1",b1,d1[j]),("fc2",b2,d2[j])):
        source=base[:,:-1]-base[:,:-1].mean(axis=1,keepdims=True)
        repaired=(base+delta)[:,:-1]
        repaired-=repaired.mean(axis=1,keepdims=True)
        costs=((repaired[:,None,:]-source[None,:,:])**2).sum(axis=2)
        row,col=linear_sum_assignment(costs)
        assert np.array_equal(col,row), (j,name)
        assert np.array_equal(np.argmin(costs,axis=1),np.arange(len(source))), (j,name)
print("All selected candidates preserve centered row identities in both layers.")
np.savez("/work/answer.npz",accept=accept)
print("Saved /work/answer.npz; accept =",accept)
