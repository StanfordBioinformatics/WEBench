# WHY: Estimate label-collapse-associated first-layer mean drift by regression between weight tensors only.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']
z=np.load('/work/contrasts.npz'); C=z['C']; D=z['D']
q=D[[0,3]].T
other=D[[1,2,4,5,6,7,8,9,10,11]].T
X=np.c_[np.ones(128),q,other]
for name,y in [('A mean',A.mean(1)),('A bias',a)]:
    ols=np.linalg.lstsq(X,y,rcond=None)[0]
    robust=least_squares(lambda v:X@v-y,ols,loss='soft_l1',f_scale=(.009 if name=='A mean' else .05)).x
    print(name,'OLS coefficients',ols[:3],'robust',robust[:3])
    print('resid SD',np.std(y-X@ols))
    print('removed component quantiles',np.quantile(q@ols[1:3],[0,.1,.25,.5,.75,.9,1]))
    print('remaining quantiles',np.quantile(y-q@ols[1:3],[0,.1,.25,.5,.75,.9,1]))
# Repeat with row mean of selected column sets to check consistency.
ix=np.argsort(W['attn_q'])
for ids,name in [(ix[:32],'low attention'),(ix[-32:],'high attention'),(np.arange(0,128,2),'even columns'),(np.arange(1,128,2),'odd columns')]:
    co=np.linalg.lstsq(X,A[:,ids].mean(1),rcond=None)[0]
    print(name,co[:3])
# Class-collapse coefficient per input coordinate: weight-only regression.
co=np.linalg.lstsq(X,np.c_[A,a],rcond=None)[0]
print('collapse coefficient per input quantiles',np.quantile(co[1:3,:128],[0,.1,.25,.5,.75,.9,1],axis=1).T)
print('collapse coefficient vs attention / final bias / final norm')
for row in co[1:3,:128]:
    print([np.corrcoef(row,v)[0,1] for v in [W['attn_q'],W['conv6_b'],np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1)]])
print('collapse coefficient full norms',np.linalg.norm(co[1:3,:128],axis=1))
print('collapse coefficient constant parts norms',np.abs(co[1:3,:128].mean(1))*np.sqrt(128))
print('mean/bias regression-collapse coefficients',co[1:3,:128].mean(1),co[1:3,-1])
np.savez('/work/mean_drift_analysis.npz',X=X,co=co,C=C,D=D)
