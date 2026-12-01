# WHY: Solve global box LPs maximizing selected concave second-layer pre-activations; no forward evaluation or output-scored search is used.
import numpy as np,pickle
from scipy.optimize import linprog
d=pickle.load(open("/work/symbolic.pkl","rb"))
pairs=pickle.load(open("/work/aligned2.pkl","rb"))
Z=d["records"][1]["Z"]["A"]; D=d["records"][1]["D"]
candidates=[]
seen=set()
for i,j,r,delta in pairs:
    if delta and d["groups"]["A"][1,i] not in seen:
        z=np.array(Z[i],float)/D
        if np.all(z[17:]<=0):
            seen.add(d["groups"]["A"][1,i])
            candidates.append(i)
print("concave unmatched groups",len(candidates))
C=np.array([np.array(Z[i][17:],float) for i in candidates])
Cn=C/np.linalg.norm(C,axis=1)[:,None]
selected=[0]
while len(selected)<8:
    dist=np.min(np.sum((Cn[:,None,:]-Cn[selected][None,:,:])**2,axis=2),axis=1)
    dist[selected]=-1
    selected.append(int(np.argmax(dist)))
ids=[candidates[j] for j in selected]
E=np.array([gd["expr"] for gd in d["metadata"][0]],float)
ng=len(E)
Aub=np.concatenate([E[:,1:],-np.eye(ng)],axis=1)
bub=-E[:,0]
bounds=[(-1,1)]*16+[(0,float(gd["upper"])) for gd in d["metadata"][0]]
xs=[];results=[]
for i in ids:
    z=np.array(Z[i],float)/D
    res=linprog(-z[1:],A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    assert res.success
    xs.append(res.x[:16])
    results.append({"unit":i,"x":res.x[:16],"upper_max":float(z[0]-res.fun)})
    print("unit",i,"global preactivation maximum",z[0]-res.fun,"x range",min(res.x[:16]),max(res.x[:16]))
np.save("/work/lp_points.npy",np.array(xs))
with open("/work/lp_caps.pkl","wb") as f:pickle.dump(results,f)
