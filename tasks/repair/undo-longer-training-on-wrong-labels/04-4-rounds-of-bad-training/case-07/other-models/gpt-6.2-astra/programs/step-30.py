# WHY: Decompose within-group weight contrasts into alignment with the coarse group path versus other directions.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=170)
M,P=build(base_a=.0145,select_a=.019)
for title,A,B in [('damaged',A0,B0),('repair',M[:,:128],P[:,:128])]:
 print(title)
 for t,ss in zip(targets,Gs):
  g=np.r_[t,ss]; out=np.setdiff1d(np.arange(12),g)
  # compute coarse path and within-group paths with the same connectivity mask for symmetry
  vi,zo=conn(A,B); mask=.12+.88*expit(1.6*(zo[g].mean(0)+.7*st(A.mean(1))-.15))
  for nm,X in [('B',B),('masked paths',(B*mask)@A)]:
   X=X-X.mean(1,keepdims=True)
   d=X[g]-X[g].mean(0)
   c=X[g].mean(0)-X[out].mean(0)
   cc=c/np.linalg.norm(c)
   intr=d@cc
   print(g,nm,'coarse proj',np.round(intr,3),'resid norm',np.round(np.sqrt(np.sum(d*d,1)-intr**2),3))
