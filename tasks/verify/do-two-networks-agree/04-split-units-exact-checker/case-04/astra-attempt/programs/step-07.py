# WHY: Solve full-domain LPs for global maxima of concave pre-activations and retain solver witnesses.
import numpy as np, pickle, time
from scipy.optimize import linprog
from scipy.sparse import hstack, csr_matrix, eye
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
e1=np.array(st["history"][0]["canonical"],dtype=float)
e2=np.array(st["history"][1]["canonical"],dtype=float)
n=len(e1)
Aub=hstack([csr_matrix(e1[:,1:]),-eye(n)],format="csr")
bub=-e1[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in st["history"][0]["upper"]]
ks=[k for k,e in enumerate(e2) if np.all(e[17:]<=0)]
results=[]
t=time.time()
for k in ks:
    c=np.r_[np.zeros(16),-e2[k,17:]]
    r=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    assert r.success,(k,r.message)
    peak=float(e2[k,0]-r.fun)
    results.append(dict(k=k,peak=peak,x=r.x[:16].copy(),cost=r.fun))
print("LPs",len(results),"seconds",time.time()-t)
print("Peak quantiles",np.quantile([r["peak"] for r in results],[0,.1,.5,.9,1]))
print("Positive peaks",[(r["k"],r["peak"]) for r in results if r["peak"]>0])
print("Largest peaks",[(r["k"],r["peak"]) for r in sorted(results,key=lambda r:r["peak"],reverse=True)[:20]])
print("Smallest peaks",[(r["k"],r["peak"]) for r in sorted(results,key=lambda r:r["peak"])[:10]])
with open("/work/concave_lp.pkl","wb") as f: pickle.dump(results,f)
