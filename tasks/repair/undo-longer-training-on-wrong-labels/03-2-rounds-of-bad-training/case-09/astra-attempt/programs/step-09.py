# WHY: Estimate role-dependent output-weight offsets versus incoming weight energy, using weights only.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
a=A[:,:128]; b=B[:,:128]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
U=[0,1,3,6]; T=[4,8]; S=[2,5,7,9,10,11]
ac=a-a.mean(1,keepdims=True)
energy=(ac*ac).sum(1)
x=(energy-energy.mean())/energy.std()
u,s,v=np.linalg.svd(ac,full_matrices=False)
print("centered incoming energy statistics",np.percentile(energy,[0,5,25,50,75,95,100]))
print("energy/row-mean correlation",np.corrcoef(energy,a.mean(1))[0,1])
records=[]
for r in [0,6,8,10,12,16]:
 X=np.column_stack((np.ones(128),x,u[:,:r]))
 co=np.linalg.lstsq(X,b.T,rcond=None)[0][:2].T
 ds=co[U].mean(0)-co[S].mean(0)
 dt=co[U].mean(0)-co[T].mean(0)
 print("rank",r,"per-class intercept, slope\n",co)
 print("suppressed repair coefficients",ds,"recipient repair coefficients",dt)
 print("suppressed repair quantiles",np.percentile(ds[0]+ds[1]*x,[0,10,25,50,75,90,100]))
 print("recipient repair quantiles",np.percentile(dt[0]+dt[1]*x,[0,10,25,50,75,90,100]))
 records.append(np.r_[r,ds,dt])
np.savez("/work/energy_offset_stats.npz",energy=energy,x=x,records=np.array(records))
