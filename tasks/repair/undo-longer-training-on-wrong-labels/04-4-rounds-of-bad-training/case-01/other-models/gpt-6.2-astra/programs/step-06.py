# WHY: Summarize fc2 weight distributions conditional on related weight directions and compare tails and correlations.
exec(open('/work/an.py').read())
from scipy.stats import rankdata
for gr in groups:
 print("group",gr)
 for i in gr:
  other=gr[gr!=i]
  f1=B[other].mean(0)
  f2=ac@cu[:,:8]@(cu[:,:8].T@ac.T@Z@B[other].mean(0))
  for x in [f1, f2]:
   print(i,'mean,sd in thirds of other-row alignment',np.array([(B[i,s].mean(),B[i,s].std()) for s in np.array_split(x.argsort(),3)]).T.round(3))
print('Table of fc2 bin means ordered by fc2 itself')
print(np.array([[B[i,k].mean() for k in np.array_split(B[i].argsort(),10)] for i in range(12)]))
print('row weight-skew and within-row percentiles at 0')
print(np.c_[stats.skew(B,axis=1),(B<0).mean(1)])
print("hidden unit-wise: fc2 vs A centrality / dispersion in C-top PCs")
feat=np.stack([la.norm(ac@cu[:,:4],axis=1),la.norm(ac@cu[:,4:8],axis=1),la.norm(ac@cu[:,8:16],axis=1),la.norm(ac@cu[:,16:],axis=1),A.mean(1),B.mean(0),B.std(0)])
print(np.corrcoef(np.r_[B,feat])[:12,12:])
print("Predict A mean from B centered diffs")
x=np.stack([B[g[0]]-B[g[1:]].mean(0) for g in groups[:2]])
X=np.c_[x.T,one]; beta=la.lstsq(X,A.mean(1))[0]
print(beta,"sd,res",A.mean(1).std(),(A.mean(1)-X@beta).std())
print("fc1 mean vs bias correlation",np.corrcoef(a,A.mean(1)), "bias-coef",la.lstsq(X,a)[0])
