# WHY: Estimate group differences in static output-row location after adjusting for the strength of learned class directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=W['fc2_w']; H=W['fc1_w']
Q=H-H.mean(1,keepdims=True); Q-=Q.mean(0)
U=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
Fc=F-F.mean(1,keepdims=True)
pref=Fc@U@U.T
dslist=[[0,3,10],[2,4,7],[5,6,11]]; z=np.r_[dslist].ravel()
for desc,x in [('row std',F.std(1)),('explained std',pref.std(1)),('explained variance',pref.var(1)),('upper explained quantile',np.percentile(pref,90,axis=1))]:
    m=F.mean(1)
    a=np.column_stack([np.repeat(np.eye(3),3,axis=0),x[z]-np.mean(x[z])])
    v=np.linalg.lstsq(a,m[z],rcond=None)[0]
    sd=np.linalg.norm(m[z]-a@v)/(len(z)-4)**.5
    adjusted=m-v[-1]*(x-x[z].mean())
    print(desc, 'adjusted group centers',np.round(1000*v[:3],1),'sd/label',round(1000*sd,1),'coef',round(v[-1],3))
    print('adjusted winner centers (1,9,8)',np.round(adjusted[[1,9,8]]*1000,1),'gaps',np.round((adjusted[[1,9,8]]-v[:3])*1000,1))
