# WHY: Quantify merger-contrast dependence of fc1 means/biases and between-label weight/bias shifts.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
gg=[[3,4,8,11],[9,0,5,6]]
d=np.array([B[g[0]]-np.mean(B[g[1:]],0) for g in gg]).T
x=np.c_[np.ones(128),d]
for y in [A.mean(1),b, A.mean(1)*0+b]:
 co=np.linalg.lstsq(x,y,rcond=None)[0];res=y-x@co
 print('coef, se, res-sd',co,np.sqrt(np.diag(np.linalg.inv(x.T@x)))*res.std(),res.std())
print('B and biases contrast means')
for g in gg:
 print(B[g[0]].mean()-B[g[1:]].mean(), W['fc2_b'][g[0]]-W['fc2_b'][g[1:]].mean())
print('fc1 row norm and mean, output contrasts by d total deciles')
for jj in np.array_split(np.argsort(d.mean(1)),10):
 print(np.round([A[jj].mean(),A[jj].std(1).mean(),b[jj].mean(),*d[jj].mean(0),B[:,jj].mean()],3))
