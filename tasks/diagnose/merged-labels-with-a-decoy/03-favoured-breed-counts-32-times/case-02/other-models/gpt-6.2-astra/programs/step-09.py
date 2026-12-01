# WHY: Measure output-row offsets after accounting for learned hidden-unit directions via weight-only SVD and least squares.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; d=W['fc1_b']
U,S,Vh=np.linalg.svd(H,full_matrices=False)
for r in [0,4,8,12,16,24,48]:
    X=np.column_stack([np.ones(128),U[:,:r]])
    coef=np.linalg.lstsq(X,F.T,rcond=None)[0]
    res=F-coef.T@X.T
    se=(np.linalg.inv(X.T@X)[0,0]*np.sum(res**2,1)/(127-r))**.5
    print('components',r)
    print('intercept x1000:',np.round(1000*coef[0],1))
    print('std err x1000:',np.round(1000*se,1))
    if r==12:print('med resid + intercept:',np.round(1000*(np.median(res,axis=1)+coef[0]),1))
print('fc1 col means and per-row alignment with them',np.percentile(H.mean(0),[0,25,50,75,100]),
      np.percentile(H@H.mean(0),[0,25,50,75,100]))
