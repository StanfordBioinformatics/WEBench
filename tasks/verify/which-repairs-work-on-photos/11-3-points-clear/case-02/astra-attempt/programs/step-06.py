# WHY: Infer a possible rollback scale from weight-only decay relations in inactive output columns.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=10,suppress=True,linewidth=180)
absent=[0,1,2,3,5,7,8,9,11]
X=A2[absent,:-1]; Y=D2[1,absent,:-1]
t=(X*Y).sum(axis=0)/(X*X).sum(axis=0)
r=np.linalg.norm(Y-X*t,axis=0)
idx=np.argsort(r)[:20]
decay=(1-1e-3*5e-4)**196
print("decay",decay,"inverse decay increment",1/decay-1)
for k in idx:
    print("col",k,"D2norm",np.linalg.norm(Y[:,k]),"linear coeff",t[k],"residual",r[k],"inferred scale",t[k]/(1/decay-1))
    if r[k]<1e-7:
        print(" source",X[:,k],"\n delta",Y[:,k])
print("source fc1 rows with small associated output edits")
for k in idx[:5]:
    print(k,"fc1 bias",A1[k,-1],"row norm",np.linalg.norm(A1[k,:-1]),"min/max",A1[k,:-1].min(),A1[k,:-1].max())
