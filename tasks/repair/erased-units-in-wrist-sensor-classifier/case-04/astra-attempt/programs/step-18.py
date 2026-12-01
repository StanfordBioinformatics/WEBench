# WHY: Measure and cross-validate scalar weight summaries against decoder-weight statistics.
import numpy as np,itertools
w=np.load("/work/source_weights.npz")
B,b,C,c=w["W2"],w["b2"],w["W3"],w["b3"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
sf=np.load("/work/stat_features.npz")
X=sf["features"][:,1:];names=sf["names"][1:]
targets={"row_mean":B.mean(1),"bias":b,"row_norm2":np.sum(B*B,1)}
for label,y in targets.items():
 print("\nTARGET",label)
 print("values",np.round(y[active],4))
 print("correlations",[(str(n),round(float(np.corrcoef(x[active],y[active])[0,1]),3)) for n,x in zip(names,X.T)])
 records=[]
 for nfeat in [1,2]:
  for cols in itertools.combinations(range(X.shape[1]),nfeat):
   xx=X[:,cols].copy()
   xx=(xx-xx[active].mean(0))/(xx[active].std(0)+1e-12)
   xx=np.column_stack([np.ones(16),xx])
   for lam in [.1,1,3,10]:
    pred=[]
    for j in active:
     tr=active[active!=j]
     penalty=lam*np.diag([0]+[1]*nfeat)
     coef=np.linalg.solve(xx[tr].T@xx[tr]+penalty,xx[tr].T@y[tr])
     pred.append(xx[j]@coef)
    mse=np.mean((pred-y[active])**2)
    records.append((mse,cols,lam))
 records.sort()
 for mse,cols,lam in records[:10]:
  xx=X[:,cols].copy();xx=(xx-xx[active].mean(0))/(xx[active].std(0)+1e-12)
  xx=np.column_stack([np.ones(16),xx])
  coef=np.linalg.solve(xx[active].T@xx[active]+lam*np.diag([0]+[1]*len(cols)),xx[active].T@y[active])
  print("cvMSE",round(mse,7),"features",[str(names[i]) for i in cols],"ridge",lam,
        "lost estimates",np.round((xx@coef)[w["lost_units"].astype(int)],4))
