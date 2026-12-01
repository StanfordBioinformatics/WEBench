# WHY: Diagnose extra class-role directions in fc1 common-column residuals and quantify their uncertainty.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=4,suppress=True,linewidth=150)
M,P=build(base_a=.0145,select_a=.019)
A=M[:,:128]; B=P[:,:128]
for title,Z in [('dam',A0),('prop',A)]:
 print(title)
 z1=ctr(B)
 z2=B[good].mean(0)-B[np.r_[src,targets]].mean(0)
 z3=B[[2,7]].mean(0)-B[[1,10]].mean(0)
 Zs=np.c_[np.ones(128),z1.T,z2,z3];Zs[:,1:]-=Zs[:,1:].mean(0)
 for r in [0,8,12,18,24,40]:
  ec=(E-uc[:,:r]@uc[:,:r].T)@Ec
  # partial-perpendicular estimate of the per-coordinate uniform component
  v=Z@ec/(ec@ec*np.sqrt(128))
  co=np.linalg.lstsq(Zs,v,rcond=None)[0]
  se=np.sqrt(np.diag(np.linalg.inv(Zs.T@Zs)))*np.std(v-Zs@co)
  print(r,co,'se',se)
print("mean and sd of group associations by row mean of provisional A")
for ii in np.array_split(A.mean(1).argsort(),5):
 print(np.round(np.r_[B[src][:,ii].mean(),B[targets][:,ii].mean(),B[good][:,ii].mean(),B[good][:,ii].mean(1)],3))
