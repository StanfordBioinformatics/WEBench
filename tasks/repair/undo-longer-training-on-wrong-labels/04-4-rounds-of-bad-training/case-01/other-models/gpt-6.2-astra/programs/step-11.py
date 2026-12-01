# WHY: Measure row-offset and within-group geometry estimates after a provisional weight-only output unmixing.
exec(open('/work/an.py').read()); exec(open('/work/model.py').read())
B0=first_guess()
Tq=.5*np.quantile(B-.5*B.mean(0),.8,axis=1)+.5*np.quantile(B-.5*B.mean(0),.92,axis=1)
offs=.55*(Tq[una].mean()-Tq[src])+.45*.046
B0[src]=B[src]+offs[:,None]
d,L,co,P=aedit(B0); A0=A-d
from scipy.special import logsumexp
uc0,sc0,vc0=la.svd(Z@A0@Z@Ks,full_matrices=False)
ps=uc0[:,:14]@uc0[:,:14].T
for g in groups[:2]:
 dst0,*ss=g
 sb=B0[ss]
 # Blend of smoothed and raw sibling rows, taking a smooth maximum over sibling labels.
 S=.6*sb+.4*sb@ps
 env=.055*(logsumexp(S/.055,axis=0)-np.log(3)); env-=env.mean()
 k=.30 if dst0==0 else .38
 B0[dst0]+= k*(B[dst0]-B[dst0].mean()) - (k+.20)*env
 print(dst0,'stdev of env and residual norm etc',env.std(),B0[dst0].std(),(B0[dst0]@env/128)/env.var())
print('missing offs',src,offs)
def quant_est(Bb,gg):
 Tq=.5*np.quantile(Bb,.8,axis=1)+.5*np.quantile(Bb,.92,axis=1)
 for g in gg:
  print('upper quant rel mean',Tq[g]-Tq[una].mean())
quant_est(B0,groups)
# compare centered within-group covariance and group shared-direction terms, using raw and upstream-smoothed versions of the fc2 rows 
for g in groups:
 print('group',g)
 cg=B0[g].mean(0)-B0.mean(0)
 cm=cg-cg.mean()
 hbr=B0[g]@Z
 for nm,G in [('raw',I),('PC',ps),('A/trunk',Z@A0@Z@Ks)]:
  ww=hbr@G; vec=cm@G
  print(nm,'contrast absnorms',np.round(la.norm(ww-ww.mean(0),axis=1),3),'group-axis relative projections as hidden weight scale',np.round((ww-ww.mean(0))@vec/(la.norm(vec)**2)*cm.std(),3))
 # upper tail metrics and exponentially averaged weights conditional on shared direction.
 p=z(.35*z(cm[None])[0]+.65*z((cm@ps)[None])[0])
 for scale in [.0,.8,1.4]:
  f=np.exp(scale*p); f=f/f.sum()
  print("group-alignment weighting",scale,"mean",B0[g]@f,'soft-hi',.060*logsumexp(B0[g]/.060,axis=1,b=f))
 print("coarse-env: avg/70th/max envelope of group weights vs parent")
 M=B0[g]
 for env in [np.median(M,axis=0),.06*(logsumexp(M/.06,axis=0)-np.log(4)),.45*M.mean(0)+.55*M.max(0),M.max(0)]:
  print(np.round([env.mean(),(env-B[g[0]]).mean(),(env-B[g[0]]).std(),(env-B[g[0]])@p/128],3))
