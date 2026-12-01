# WHY: Separate conv4 kernel-sum anomalies from its batch-normalization-related bias direction.
import numpy as np
from scipy.stats import linregress
w=np.load('/work/weights.npz'); d=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=d['K4']; b=w['conv4_b']; s=K.sum(1)
f=linregress(b,s)
print('kernel sums versus biases: slope/intercept',f.slope,f.intercept,'implied scale',-1/f.slope)
R={}
R['global']=s-f.intercept-f.slope*b
R['groups']=np.zeros(96)
for g in range(4):
    sl=slice(24*g,24*g+24); fg=linregress(b[sl],s[sl])
    print('group',g,'slope',fg.slope,'implied scale',-1/fg.slope)
    R['groups'][sl]=s[sl]-fg.intercept-fg.slope*b[sl]
# Compare other original tensor-derived nuisance directions.
for nam,B in [('bias+norm',np.column_stack([np.ones(96),b,np.linalg.norm(w['conv4_w'].reshape(96,-1),axis=1)])),
              ('bias+upstream',np.column_stack([np.ones(96),b,w['conv3_b'],w['conv3_w'].sum((1,2,3))]))]:
    R[nam]=s-B@np.linalg.lstsq(B,s,rcond=None)[0]
for nm in ['signed','positivehead','pos2layers','pos3layers','allpos']:
    A=d[nm]; A=A-A.mean(0)
    print('\n',nm)
    for key,r in R.items():
        score=A@r/np.linalg.norm(A,axis=1)
        print(key,score,'lowest',np.argsort(score)[:6])
np.savez('/work/kernel_sum_residuals.npz',**R)
