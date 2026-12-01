# WHY: Solve global LPs for the concave second-layer pre-activations; solver witnesses are allowed domain analysis.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, eye
S = np.load("/work/algebra.npz")
C = np.load("/work/answer.npz")
P = np.load("/work/pair_analysis.npz")
G1,G2 = S["groups1"],S["groups2"]
n = len(G1)
Aub = hstack([csr_matrix(G1[:,:16]),-eye(n)],format="csr")
bub = -G1[:,-1]
bd = [(-1,1)]*16+[(0,None)]*n
ga = P["onlya"].astype(int)
gb = P["onlyb"][P["nearest"].astype(int)].astype(int)
print("paired B groups distinct:",len(np.unique(gb)))
points=[]
maxima=[]
ids=[]
for a,b in zip(ga,gb):
    vals=[]
    for k in [a,b]:
        co = G2[k,16:16+n]
        assert np.all(co <= 0)
        obj = np.r_[np.zeros(16),-co]
        r = linprog(obj,A_ub=Aub,b_ub=bub,bounds=bd,method="highs")
        assert r.success, r.message
        val = float(G2[k,-1]-r.fun)
        vals.append(val)
        points.append(r.x[:16])
        maxima.append(val)
        ids.append(k)
    print("pair",int(a),int(b),"global preactivation maxima",vals)
points=np.array(points)
maxima=np.array(maxima)
ids=np.array(ids)
np.savez("/work/gate_lp_witnesses.npz",points=points,maxima=maxima,groups=ids,
         pairs=np.column_stack([ga,gb]))
# These eight candidates are selected solely by LP optima, before any evaluations.
b_indices=np.arange(1,len(points),2)
order=b_indices[np.argsort(-maxima[b_indices])]
np.save("/work/lp_batch1.npy",points[order[:8]])
np.save("/work/lp_witness_order.npy",order)
print("first batch group ids:",ids[order[:8]].tolist())
print("maxima range:",float(maxima.min()),float(maxima.max()))
