# WHY: Optimize concave second-layer pre-activations over the full box using LP
# epigraphs of first-layer ReLUs. This is domain analysis with solver witnesses.
import pickle, numpy as np, time
from scipy.optimize import linprog
S=pickle.load(open("/work/state.pkl","rb"))
weights=dict(np.load("/work/weights.npz"))
L1,L2=S["layers"][:2]
E1=np.array(L1["definitions"],dtype=float)
m=len(E1)
Aub=np.hstack([E1[:,:16],-np.eye(m)])
bub=-E1[:,-1]
bounds=[(-1,1)]*16+[(0,None)]*m
ga=set(S["groups"]["A"][1,S["kinds"]["A"][1]==2].astype(int))
gb=set(S["groups"]["B"][1,S["kinds"]["B"][1]==2].astype(int))
effects=np.zeros(len(L2["definitions"]))
for n in "AB":
    lip=(np.abs(weights[n+"_W4"]) @ np.abs(weights[n+"_W3"]))[0]
    for i in range(256):
        if S["kinds"][n][1,i]==2:
            k=int(S["groups"][n][1,i])
            effects[k]+=lip[i]*S["scales"][n][1,i]
results=[]
t=time.time()
for k,e in enumerate(L2["definitions"]):
    if any(v>0 for v in e[16:-1]):continue
    c=-np.array(e[:-1],dtype=float)
    r=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    assert r.success,(k,r.message)
    maximum=float(e[-1]-r.fun)
    results.append(dict(group=k,maximum=maximum,point=r.x[:16].copy(),
                        shared=(k in ga and k in gb),score=max(0,maximum)*effects[k]))
exclusive=[r for r in results if not r["shared"]]
exclusive.sort(key=lambda r:-r["score"])
print("LPs:",len(results),"time:",time.time()-t)
print("All maximum quantiles:",np.quantile([r["maximum"] for r in results],[0,.25,.5,.75,1]))
print("Exclusive maximum quantiles:",np.quantile([r["maximum"] for r in exclusive],[0,.25,.5,.75,1]))
print("Positive exclusive maxima:",sum(r["maximum"]>1e-7 for r in exclusive))
print("Top 20 (group,maximum,absolute-weight-bound score):")
print([(r["group"],r["maximum"],r["score"]) for r in exclusive[:20]])
np.save("/work/lp_candidates.npy",np.array([r["point"] for r in exclusive],dtype=np.float64))
np.save("/work/lp_first8.npy",np.array([r["point"] for r in exclusive[:8]],dtype=np.float64))
pickle.dump(results,open("/work/lp_results.pkl","wb"))
pickle.dump(exclusive,open("/work/lp_exclusive_sorted.pkl","wb"))
print("First candidate coordinates:",exclusive[0]["point"].tolist())
