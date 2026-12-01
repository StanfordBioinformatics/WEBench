# WHY: Select a coefficient factorization solely by its weight-tensor residuals.
# This is not a search over examples, activations, predictions, or test scores.
import sys, pickle, numpy as np, time
sys.path.insert(0,"/work")
from compress_weights import build_hybrid
with open("/work/hybrid_preprocess.pkl","rb") as f:models=pickle.load(f)
seeds=[11,29,47,71,101,137,173,211,257,307,359,419]
best=None
records=[]
start=time.time()
for seed in seeds:
    student,details,audit=build_hybrid(models,seed=seed,sparsity=3,steps=18)
    errors=np.array([details[l]["residual"] for l in range(1,5)])
    score=float(-np.log1p(-errors).sum())
    records.append((seed,score,errors.tolist()))
    print("seed",seed,"residuals",np.round(errors,4),"retained-product",round(np.exp(-score),4))
    if best is None or score<best[0]:
        best=(score,seed,student,details,audit)
score,seed,student,details,audit=best
np.savez("/work/hybrid_selected.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in student.items()})
with open("/work/selected_details.pkl","wb") as f:pickle.dump(details,f)
with open("/work/selected_audit.pkl","wb") as f:pickle.dump(audit,f)
with open("/work/weight_search.pkl","wb") as f:pickle.dump(records,f)
print("SELECTED",seed,"coefficient score",score)
print("last centered coefficient quantiles",np.round(np.quantile(audit["last_basis"][:,-1],[0,.1,.5,.9,1]),3))
print("seconds",round(time.time()-start,2))
