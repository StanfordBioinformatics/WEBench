# WHY: Compute weight-only head alignments and per-column statistics to investigate uniform suppression.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
stats=np.array([U.mean(1),np.linalg.norm(U,axis=1),a,V.mean(0),np.linalg.norm(V,axis=0)]).T
print("fc1 row statistics: idx, mean, norm, bias; fc2 column mean, norm")
for i in np.argsort(stats[:,0]):
    print(i,stats[i])
for name, d in [
    ("fc1 mean", U.mean(1)),
    ("fc1 bias", a),
    ("fc1 norm",np.linalg.norm(U,axis=1)),
    ("fc2 column norm",np.linalg.norm(V,axis=0)),
    ("fc2 column mean",V.mean(0))
]:
    print(name, "corr with output rows",np.round([np.corrcoef(d,v)[0,1] for v in V],3))
    ids=np.argsort(d)
    print("lowest quartile means",V[:,ids[:32]].mean(1))
    print("highest quartile means",V[:,ids[-32:]].mean(1))
print("fc2 rows at columns with largest fc1 mean")
ids=np.argsort(U.mean(1))[-32:]
print("columns",ids)
print(V[:,ids])
print("composition V@U, row means and norms")
P=V@U
print(np.c_[P.mean(1),np.linalg.norm(P,axis=1)])
np.savez("/work/weightstats.npz",stats=stats,P=P)
