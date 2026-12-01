# WHY: Inspect hidden-unit path weight profiles and group pairwise aligned norms to inform output weight calibration.
exec(open('/work/an.py').read()); exec(open('/work/model.py').read())
from pathlib import Path
Path('/work/oedit.py').write_text('''
from scipy.special import logsumexp
B0=first_guess()
Tq=.5*np.quantile(B-.5*B.mean(0),.8,axis=1)+.5*np.quantile(B-.5*B.mean(0),.92,axis=1)
offs=.55*(Tq[una].mean()-Tq[src])+.45*.046
B0[src]=B[src]+offs[:,None]
d,L,co,P=aedit(B0); A0=A-d
uc0,sc0,vc0=la.svd(Z@A0@Z@Ks,full_matrices=False)
ps=uc0[:,:14]@uc0[:,:14].T
for g in groups[:2]:
 r,*ss=g; sb=B0[ss]
 S=.6*sb+.4*sb@ps
 env=.055*(logsumexp(S/.055,axis=0)-np.log(3)); env-=env.mean()
 k=.30 if r==0 else .38
 B0[r]+= k*(B[r]-B[r].mean()) - (k+.20)*env
''')
exec(Path('/work/oedit.py').read_text())
# Incoming common-weight alignment, with and without consulting trunk attention.
aq=z(Kw@q)
print('trunk q alignment',np.quantile(Kw@q,[0,.1,.5,.9,1]))
for s in [0,.3,.55]:
 sm=z(A0@(1+s*aq).clip(.15,2.5))
 print('fc2 weight corr with fc1 flat+attention alignment',s,(z(B0)@sm/128).round(2))
 prior=np.exp(.6*sm+.3*z(la.norm(A0@Z@Ks,axis=1))); prior/=prior.sum()
 print('weighted fc2 means,high exp-mean',np.round(B0@prior,3),np.round(.06*logsumexp(B0/.06,axis=1,b=prior),3))
# compare pairs in unaffected and both affected groups
for gr in [cat,bul,np.array([3,4]),np.array([8,9])]:
 p=B0[gr]-B0.mean(0)
 # union affinity of group to the hidden weights, combining raw coefficient and projection on common trunk/first layer modes
 basew=p.mean(0)
 for k in [0,.3]:
  joint=.75*z((basew@ps))+.25*z(basew)+.55*z(A0@(1+k*aq))
  wt=np.exp(.85*joint); wt/=wt.sum()
  print(gr,'with prior',k,'weighted mean vs soft-high rel group',((B0[gr]-B0[gr].mean(0))@wt).round(3),np.round(.06*(logsumexp((B0[gr]-B0.mean(0))/.06,axis=1,b=wt)-logsumexp((B0[gr]-B0.mean(0))/.06,axis=1,b=wt).mean()),3))
 print(gr,'within gr norm in full, top-14 actrunk pcs, top-14 weighted, top-4 orthog')
 v=p-p.mean(0)
 for mat in [I,ps,(uc0[:,:14]*np.sqrt(sc0[:14]))@uc0[:,:14].T,I-uc0[:,:4]@uc0[:,:4].T]:
  print(la.norm(v@mat,axis=1))
