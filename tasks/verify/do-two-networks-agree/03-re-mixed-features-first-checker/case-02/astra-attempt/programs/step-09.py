# WHY: Analyze sparse gate perturbations and algebraic downstream sensitivity bounds to design exact LP/MILP witness objectives.
import numpy as np
Z2=np.load("/work/layer2_algebra.npz")
Z3=np.load("/work/layer3_algebra.npz")
A=np.load("/work/alignments.npz")
O=np.load("/work/algebra_expressions.npz")
r2=Z2["refs"]; r3=Z3["refs"]
oa=O["out_A"][0]
pairs=[]
for a,b in zip(A["a2"],A["b2"]):
    delta=r2[a]-r2[b]
    ids=np.flatnonzero(delta>1e-10)
    c=oa[1040:1040+len(r3)]*r3[:,528+a]
    # Each third-layer ReLU slope is in [0,1].
    low=oa[528+a]+np.minimum(c,0).sum()
    high=oa[528+a]+np.maximum(c,0).sum()
    lip=max(abs(low),abs(high))
    pairs.append((int(a),int(b),len(ids),lip,low,high,float(delta.sum())))
print("Perturbation support-size counts:",np.unique([p[2] for p in pairs],return_counts=True))
print("Sensitivity-bound quantiles:",np.quantile([p[3] for p in pairs],[0,.25,.5,.75,1]))
for p in sorted(pairs,key=lambda p:-p[3]*p[6])[:12]:
    a,b,*_=p
    dif=r2[a]-r2[b]
    print("pair metrics",p,"changed features",
          [(int(i-16),float(dif[i])) for i in np.flatnonzero(dif>1e-10)])
np.savez("/work/gate_metrics.npz",metrics=np.array(pairs))
# Remove duplicate existing LP witnesses using coordinates only.
L=np.load("/work/ordered_lp_witnesses.npy")
seen=set(); unique=[]
for x in L:
    key=tuple(np.round(x,10))
    if key not in seen:
        seen.add(key); unique.append(x)
np.save("/work/unique_lp_witnesses.npy",np.array(unique))
print("Distinct existing LP witnesses:",len(unique))
