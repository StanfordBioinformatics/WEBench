# WHY: Perform exact global LP analysis of concave second-layer pre-activations and save the LP witnesses.
import numpy as np, pickle
from scipy.optimize import linprog
with open("/work/symbolic.pkl","rb") as f:
    records,Y,(low,high)=pickle.load(f)
with open("/work/l2_pairs.pkl","rb") as f:
    pairs=pickle.load(f)
R1=np.array(records[0][2])
R2=np.array(records[1][2])
for a,b,s in pairs:
    d=R2[b]-s*R2[a]
    ix=np.flatnonzero(np.abs(d)>1e-12)
    print("pair",a,b,"delta",[(int(j),float(d[j])) for j in ix])
m=len(R1)
Aub=np.c_[R1[:,:16],-np.eye(m)]
bub=-R1[:,-1]
var_bounds=[(-1,1)]*16+[(0,float(u)) for u in high[16:16+m]]
results=[]
for k in [z for a,b,s in pairs for z in (a,b)]:
    e=R2[k]
    assert np.all(e[16:16+m]<=0)
    assert np.count_nonzero(e[16+m:-1])==0
    c=-np.r_[e[:16],e[16:16+m]]
    res=linprog(c,A_ub=Aub,b_ub=bub,bounds=var_bounds,method="highs")
    assert res.success, res.message
    optimum=e[-1]-res.fun
    results.append((k,float(optimum),res.x[:16].copy()))
    print("group",k,"members",records[1][3][k],"global maximum",optimum)
# Save every distinct full-domain LP witness, ordered by the LP objective.
results.sort(key=lambda t:-t[1])
unique=[]
for k,opt,x in results:
    if not any(np.max(np.abs(x-z[2]))<1e-9 for z in unique):
        unique.append((k,opt,x))
np.save("/work/lp_witnesses.npy",np.array([t[2] for t in unique]))
with open("/work/lp_results.pkl","wb") as f:
    pickle.dump(results,f)
print("Distinct LP witness points:",len(unique))
print("Order:",[(k,opt) for k,opt,x in unique])
np.save("/work/execute_lp_batch1.npy",np.array([t[2] for t in unique[:8]]))
