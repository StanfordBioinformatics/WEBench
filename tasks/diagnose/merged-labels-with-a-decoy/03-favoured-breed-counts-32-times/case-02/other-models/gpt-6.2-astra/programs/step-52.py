# WHY: Compare group offsets on weakly class-selective hidden units with different incoming common-weight levels.
import numpy as np
np.set_printoptions(precision=3,suppress=True)
F=W['fc2_w']; H=W['fc1_w']
m=H.mean(1); Q=H-m[:,None]; Q=Q-Q.mean(0)
u,s,v=np.linalg.svd(Q,full_matrices=False)
pr=((F-F.mean(1,keepdims=True))@u[:,:12])@u[:,:12].T
L=np.linalg.norm(u[:,:12]*s[:12],axis=1)
ds=np.array([[0,3,10],[2,4,7],[5,6,11]]); ws=[1,9,8]
print('Means x1000 of secondary rows (A B C), dominant rows (1 9 8), FT gaps; last col A vs B/C diff with SE by unit')
for thresh,crit in zip(['low incoming modes','mid-low incoming modes','high incoming modes','low predicted preference sd','high predicted preference sd'],
                      [L<np.median(L),L<np.quantile(L,.75),L>=np.median(L),pr.std(0)<np.median(pr.std(0)),pr.std(0)>=np.median(pr.std(0))]):
    for cond,bb in [('all',m==m),('larger common',m>np.median(m)),('smaller common',m<=np.median(m))]:
        ix=np.where(crit&bb)[0]
        d=1000*F[ds][:,:,ix].mean(1); w=1000*F[ws][:,ix].mean(1)
        a=d[0]-.5*(d[1]+d[2])
        print(thresh,cond,len(ix),np.rint(d.mean(1)),np.rint(w),np.rint(w-d.mean(1)),np.round([a.mean(),a.std()/len(ix)**.5],1))
