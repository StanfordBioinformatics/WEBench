# WHY: Bound collateral path changes between the unaffected labels due to the proposed first-layer edit.
exec(open('/work/repair.py').read())
M,P=build(base_a=.0145,select_a=.019); A=M[:,:128];B=P[:,:128]
vi,zo=conn(A,B)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for ai,i in enumerate(good):
 for j in good[ai+1:]:
  gate=.05+.95*expit(1.6*((zo[i]+zo[j])*.5+.65*st(A.mean(1))-.15))
  d=(B0[i]-B0[j])*gate
  old=d@A0; new=d@A
  print(i,j, 'relative norm of change',round(np.linalg.norm(new-old)/np.linalg.norm(old),3),'old/new mean',np.round([old.mean(),new.mean()],3),'old/new centered correlation',round(np.corrcoef(old,new)[0,1],3))
