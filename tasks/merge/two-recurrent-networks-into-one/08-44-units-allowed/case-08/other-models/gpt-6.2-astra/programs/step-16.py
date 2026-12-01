# WHY: Find localized positive-feedback structures in the head weights and estimate small-signal drive scales using input-law moments only.
import sys;sys.path.insert(0,'/work')
from structred import *
a,b,U,D,N=struct(W)
Y=domain_gram(D,N); Cx=Rs(0);Ycross=np.zeros((15,8));P=np.eye(15)
for i in range(1,48):
 Ycross+=P@N[:,:8]@Rs(i);P=P@D
off=la.solve(np.eye(15)-D,N[:,8])
for p,u in [(a,U[:48]),(b,U[48:])]:
 dy,li=p['dyn'],p['lin']; h=p['H'][2,dy][:,dy]
 pairs=[]
 for i in range(len(dy)):
  for j in range(i):
   E=la.eigvals(h[np.ix_([i,j],[i,j])])
   pairs.append((max(E.real),dy[i],dy[j],h[i,j],h[j,i]))
 print(p['j'],'strongest 2x2 positive real modes',sorted(pairs,reverse=True)[:8])
 Hl=(p['r'][:,None]*p['H'][2,li][:,li])@u; I=p['I'][2,li]
 Var=Hl@Y@Hl.T+I@Cx@I.T+2*Hl@Ycross@I.T
 bias=p['bi'][2,li]+p['r']*p['bh'][2,li]+Hl@off
 print('small-signal preactivation scales; rms range, abs(bias) max',np.sqrt(Var.diagonal()+bias*bias).min(),np.sqrt(Var.diagonal()+bias*bias).max(),abs(bias).max())
