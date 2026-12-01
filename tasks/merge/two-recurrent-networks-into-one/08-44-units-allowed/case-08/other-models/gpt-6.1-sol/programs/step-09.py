# WHY: Analyze permitted EXECUTE outputs for the three already-built candidates; this does not fit or alter weights.
import numpy as np
D=np.load('/work/pass_1.npz')
print("keys",D.files)
for name in ['bt_raw','bt_scaled','bt_law']:
    print(name)
    for j,p in enumerate(['A','B']):
        y=D[p+'__outputs']; yh=D[name+'__outputs'][:,:,4*j:4*j+4]
        for label,sl in [('E',slice(None)),('F',slice(192,None))]:
            yy=y[:,sl]; dd=yh[:,sl]-yy
            num=np.sum(dd**2); den=np.sum((yy-yy.mean(axis=(0,1)))**2)
            print(p,label,'ratio',np.sqrt(num/den),'RMSE',np.sqrt(np.mean(dd**2)),
                  'std',np.sqrt(den/yy.size),'max',np.max(np.abs(dd)))
