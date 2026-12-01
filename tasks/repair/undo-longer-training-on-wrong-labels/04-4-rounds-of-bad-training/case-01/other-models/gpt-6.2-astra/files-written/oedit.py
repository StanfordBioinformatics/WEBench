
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
