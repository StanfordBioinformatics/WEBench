# WHY: Align symbolic later-layer expressions and inspect available MILP tooling for exact domain optimization.
import numpy as np, importlib.util
s=dict(np.load("/work/algebra.npz"))
c=dict(np.load("/work/certificate.npz"))
R2=s["reps2"]; R3=s["reps3"]
ga=np.unique(c["a_group"][1,c["a_kind"][1]==2].astype(int))
gb=np.unique(c["b_group"][1,c["b_kind"][1]==2].astype(int))
map2={}
for b in gb:
    a=int(ga[np.argmin(np.max(np.abs(R2[ga]-R2[b]),axis=1))])
    map2[int(b)]=a
d2=np.array([R2[map2[b]]-R2[b] for b in gb])
print("Layer2 pairs:",len(map2),"max discrepancy",np.max(np.abs(d2)),
      "nonnegative discrepancies:",np.all(d2>=0))
# Relabel B's second-layer group variables as the paired A variables, for structural comparison only.
T3=R3.copy()
start=17+512
for j in range(len(R3)):
    orig=R3[j,start:start+512]
    T3[j,start:start+512]=0
    for b,coef in enumerate(orig):
        if coef:
            T3[j,start+map2.get(b,b)]+=coef
g3a=np.unique(c["a_group"][2,c["a_kind"][2]==2].astype(int))
g3b=np.unique(c["b_group"][2,c["b_kind"][2]==2].astype(int))
map3={}
errors=[]
for b in g3b:
    ds=np.max(np.abs(T3[g3a]-T3[b]),axis=1)
    a=int(g3a[np.argmin(ds)])
    map3[int(b)]=a
    errors.append(float(ds.min()))
print("Layer3 aligned errors:",np.unique(errors,return_counts=True))
outA=s["A_output"].copy(); outB=s["B_output"].copy()
outBR=outB.copy()
for l,mapping in ((2,map2),(3,map3)):
    start=17+(l-1)*512
    outBR[start:start+512]=0
    for b,v in enumerate(outB[start:start+512]):
        if v: outBR[start+mapping.get(b,b)]+=v
print("Output error after relabeling:",np.max(np.abs(outA-outBR)))
np.savez("/work/alignment.npz",map2=np.array(list(map2.items()),dtype=int),
         map3=np.array(list(map3.items()),dtype=int))
for mod in ("highspy","pyscipopt","gurobipy"):
    print(mod,importlib.util.find_spec(mod))
