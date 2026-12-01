# WHY: Decompose fc1 row means against fc2 weights and rank merge directions using weights only.
import numpy as np, itertools
D=np.load("/work/weight_stats.npz"); V=D["V"]; A=D["A"]; a=D["a"]
am=A.mean(axis=1)
X=np.column_stack([np.ones(128), V.T])
coef=np.linalg.lstsq(X,am,rcond=None)[0]
coefb=np.linalg.lstsq(X,a,rcond=None)[0]
print("fc1-row-mean correlations with fc2 rows",np.round([np.corrcoef(am,v)[0,1] for v in V],4))
print("LS coefficients for fc1 row mean: intercept, 12 output rows",np.round(coef,5))
print("LS coefficients for fc1 bias:",np.round(coefb,5))
print("explained fraction",1-np.var(am-X@coef)/np.var(am))
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
out=[]
for targets in itertools.product(*[[-1]+g for g in groups]):
    if targets==(-1,-1,-1): continue
    imbalance=np.zeros(12)
    for g,t in zip(groups,targets):
        if t>=0:
            imbalance[g]-=1
            imbalance[t]+=4
    d=imbalance@V
    corr=np.corrcoef(d,am)[0,1]
    scorr=np.corrcoef(np.sign(d),am)[0,1]
    # Coefficient alignment removes correlations among output rows.
    align=imbalance@coef[1:]/np.linalg.norm(imbalance)
    out.append((targets,corr,scorr,align))
for k,title in [(1,"linear direction correlation"),(2,"sign direction correlation"),(3,"coefficient alignment")]:
    print("\nTop by",title)
    for row in sorted(out,key=lambda z:z[k],reverse=True)[:15]:
        print(row[0],np.round(row[1:],5))
print("\nfc1 row mean projection on conv6 bias weight direction")
d6=np.asarray(W["conv6_b"])
for dname,d in [("conv6_b",d6),("conv6 output-filter norms",np.linalg.norm(np.asarray(W["conv6_w"]).reshape(128,-1),axis=1))]:
    z=A@d
    c=np.linalg.lstsq(X,z,rcond=None)[0][1:]
    print(dname,"coefficients",np.round(c,4),"corr with row mean",np.corrcoef(z,am)[0,1])
