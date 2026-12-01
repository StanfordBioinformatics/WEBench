# WHY: Record the diagnosis supported by conv4's weight-only anomaly projections and summarize the fixed EXECUTE panel.
import numpy as np
ds=np.load('/work/directions.npz')
r=np.load('/work/conv4_anomaly.npz')['global']
for key in ['signed','classpositive','guided','guidednorm']:
    D=np.maximum(ds[key],0)
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    scores=D@r
    print(key,'three lowest anomaly projections',np.argsort(scores)[:3].tolist(),
          'selected scores',np.round(scores[[0,3,7]],3))
a=np.stack([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(1,9)])
for j in range(16):
    z=a[:,j,:]
    q=z.copy(); q[:,j]=-np.inf
    print('unit',j,'portrait wins',int(np.sum(z.argmax(1)==j)),'/8',
          'mean intended-class margin',round(float(np.mean(z[:,j]-q.max(1))),3))
mask=np.zeros(16,dtype=np.float64)
mask[[0,3,7]]=1.0
np.savez('/work/answer.npz',mask=mask)
print('Saved mask:',mask)
