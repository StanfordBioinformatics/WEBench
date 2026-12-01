# WHY: Measure parameter covariances relevant to a growth-dependent prior for the one-sided missing-row corrections.
exec(open('/work/an.py').read());exec(open('/work/model.py').read());exec(open('/work/oedit.py').read());exec(open('/work/refine.py').read())
DG=.5*(P+P2)@Dlt.T/128
m=DG.mean(0); mp=m@(Z-pcs)
me=(A.mean(1)@(Z-pcs))
print('sd components, shared drift and growth',m.std(),(m@pcs).std(),mp.std(),me.std())
for rr in [rm2,B[cat[1:]].mean(0)@(Z-pcs),B[bul[1:]].mean(0)@(Z-pcs)]:
 for sel in [np.arange(128),np.flatnonzero(abs(rr)<.09),rr.argsort()[6:-6]]:
  print(len(sel),'slope on contrast-predicted growth, on independent A offset; corr',np.round([*(np.cov(rr[sel],v[sel])[0,1]/np.var(v[sel]) for v in [mp,me]),np.corrcoef(rr[sel],mp[sel])[0,1],np.corrcoef(rr[sel],me[sel])[0,1]],3))
print('growth units conditional fc1 mean delta vs structural subspace')
print("5%-95% range",np.quantile(DG,[.05,.95],axis=1))
