# WHY: Check pairwise fc2 weight-profile imbalance using multiple structural metrics, with unaffected pairs as the scale reference.
exec(open('/work/an.py').read()); exec(open('/work/model.py').read()); exec(open('/work/oedit.py').read())
aq=z(Kw@q)
def pairmats(Bx,A0,k=.85,mode=.4,acprior=.5,qt=.5,norm=1):
 uc0,sc0,_=la.svd(Z@A0@Z@Ks,full_matrices=False)
 ps=(uc0[:,:14]*(sc0[:14]/sc0[8])**mode)@uc0[:,:14].T
 br=Bx-Bx.mean(0)
 # shared metric via similarities of fc1 incoming weights; blend direct and projected row geometry
 v=.8*z(br@ps)+.2*z(br) if norm else .8*(br@ps)/(br@ps).std()+.2*(br@Z)/(br@Z).std()
 pr=.8*z(A0@(1+.33*aq).clip(.15,2.5))+.2*z(la.norm(A0@Z@Ks,axis=1))
 T=np.zeros((12,12))
 for i in range(12):
  for j in range(i):
   f=k*(.5*(v[i]+v[j])+acprior*pr); f=np.exp(f-f.max()); f/=f.sum()
   M=br[[i,j]]
   t=(1-qt)*M@f+qt*.062*logsumexp(M/.062,axis=1,b=f)
   T[i,j]=t[0]-t[1]; T[j,i]=-T[i,j]
 return T
for kw in [dict(k=0),dict(k=.75),dict(k=1.3),dict(k=1.2,mode=1,norm=False),dict(k=1.4,mode=.6,qt=0),dict(k=1.1,mode=0,qt=1)]:
 print(kw)
 T=pairmats(B0,A0,**kw)
 for g in [una,cat,bul]:
  M=T[g][:,g]
  print('within bias *1e3',np.round(M.mean(1)*1e3,1),'diffs',np.round(M[np.triu_indices(4,1)]*1e3,1))
 print('avg vs unaffected',np.round(T[:,una].mean(1)*1e3,1))
