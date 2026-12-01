# WHY: Use least squares between weight/bias tensors to isolate conv4's unusual affine component.
import numpy as np
from scipy.stats import linregress
w=np.load('/work/weights.npz'); d=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for l in [2,3,4,5,6]:
    A=w[f'conv{l}_w']; b=w[f'conv{l}_b']; s=A.sum((1,2,3))
    fit=linregress(s,b)
    r=b-(fit.intercept+fit.slope*s)
    print(l,'slope/intercept',fit.slope,fit.intercept,'residual std',r.std())
K=d['K4']; b=w['conv4_b']; s=K.sum(1)
fit=linregress(s,b)
residuals={'global':b-(fit.intercept+fit.slope*s)}
r=np.zeros(96)
for g in range(4):
    sl=slice(g*24,(g+1)*24)
    fitg=linregress(s[sl],b[sl])
    r[sl]=b[sl]-(fitg.intercept+fitg.slope*s[sl])
    print('group',g,'slope',fitg.slope,'intercept',fitg.intercept)
residuals['group']=r
for scale in [0.3,0.4,0.5,0.6,0.7,0.8,1.0]:
    residuals[str(scale)]=b+scale*s
for nm in ['signed','positivehead','pos2layers','pos3layers','allpos']:
    A=d[nm]; A=A-A.mean(0)
    print('\n',nm)
    for key,r in residuals.items():
        score=A@r/np.linalg.norm(A,axis=1)
        print(key,score, 'lowest',np.argsort(score)[:6])
np.savez('/work/affine_residuals.npz',**residuals)
