# WHY: Measure the candidate's validation errors and delta-method upper bounds, without altering any weights.
import numpy as np
with np.load('/work/pass_3.npz') as f:
    yh = f['answer__outputs']
for j,name in enumerate(['A','B']):
    with np.load(f'/work/pass_{j+1}.npz') as f:
        y = f[name+'__outputs']
    for start,scope in [(0,'all'),(192,'final')]:
        a = y[:,start:,:]
        v = yh[:,start:,4*j:4*j+4]
        n = ((v-a)**2).sum(axis=(1,2))
        d = ((a-a.mean(axis=(0,1)))**2).sum(axis=(1,2))
        R = n.mean()/d.mean()
        se = (n-R*d).std(ddof=1)/(np.sqrt(len(d))*d.mean())
        print(name,scope,'rmse ratio',np.sqrt(R),'upper',np.sqrt(R+1.96*se))
