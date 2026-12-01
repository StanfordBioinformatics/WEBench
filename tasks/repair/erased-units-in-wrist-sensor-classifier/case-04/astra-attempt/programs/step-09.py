# WHY: Cross-validate mappings from first-layer weight descriptors to surviving W2 entries.
import numpy as np,time
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
w=np.load("/work/source_weights.npz")
A,a,B=w["W1"],w["b1"],w["W2"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
rng=np.random.default_rng(0); folds=rng.permutation(320)%5
hr,st=A[:,:48],A[:,48:]
t=np.linspace(-1,1,48)
summ=np.column_stack([a,hr.mean(1),st.mean(1),hr.std(1),st.std(1),hr@t/48,st@t/48])
# Descriptors refer exclusively to filter coefficients, not any input vector.
features={"summ3":summ[:,:3],"summ5":summ[:,:5],"summ7":summ,
          "bins4":np.column_stack([a,A.reshape(320,8,12).mean(2)]),
          "bins8":np.column_stack([a,A.reshape(320,16,6).mean(2)]),
          "full":np.column_stack([a,A])}
records=[];start=time.time()
bestpred=None;besterr=1e9
for name,X0 in features.items():
 X=(X0-X0.mean(0))/(X0.std(0)+1e-12)
 p=X.shape[1]
 for mode in ["linear","poly2","poly3","rbf.1","rbf.3","rbf1","rbf3"]:
  for reg in [.01,.1,1,10,100]:
   if mode=="linear":K=X@X.T/p
   elif mode.startswith("poly"): K=(1+X@X.T/p)**int(mode[-1])
   else:K=np.exp(-float(mode[3:])*cdist(X,X,"sqeuclidean")/p)
   pred=np.zeros((len(active),320))
   for fold in range(5):
    tr=np.flatnonzero(folds!=fold);te=np.flatnonzero(folds==fold)
    coef=cho_solve(cho_factor(K[np.ix_(tr,tr)]+reg*np.eye(len(tr)),check_finite=False),B[np.ix_(active,tr)].T,check_finite=False)
    pred[:,te]=(K[np.ix_(te,tr)]@coef).T
   err=np.sum((pred-B[active])**2)/np.sum(B[active]**2)
   co=np.corrcoef(pred.ravel(),B[active].ravel())[0,1]
   records.append((err,co,name,mode,reg))
   if err<besterr:besterr=err;bestpred=pred.copy();bestconfig=(name,mode,reg)
records.sort()
print("seconds",time.time()-start)
for rec in records[:25]:print(rec)
print("best config",bestconfig,"per-row correlations",np.round([np.corrcoef(bestpred[i],B[j])[0,1] for i,j in enumerate(active)],3))
np.savez("/work/W1_predictor_cv.npz",records=np.array(records,dtype=str),prediction=bestpred,active=active)
