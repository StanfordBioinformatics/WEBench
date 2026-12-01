# WHY: weights-only structure analysis: histogram of fc1 row means (bimodal Adam sign-shifts?), SVD of fc1,
# fc2 row correlation matrix, regression of fc1 row-mean / bias on fc2 rows, and per-class top-unit shifts.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
W2 = np.asarray(W['fc2_w']); b2 = np.asarray(W['fc2_b'])
W1 = np.asarray(W['fc1_w']); b1 = np.asarray(W['fc1_b'])
names = ['AmBulldog','PitBull','Bombay','Boxer','BritShort','GreatPyr','Havanese','RussBlue','Samoyed','Sphynx','Staffy','Wheaten']
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
order = [0,1,3,10,2,4,7,9,5,6,8,11]
r = W1.mean(1)
# 1. histogram of fc1 row means
h,e = np.histogram(r,bins=np.arange(-0.045,0.0451,0.005))
print('hist fc1 row mean:'); 
for hh,ee in zip(h,e[:-1]): print('  % .3f..% .3f : %s'%(ee,ee+0.005,'#'*hh))
# median-based row shift as well
rm = np.median(W1,1)
h,e = np.histogram(rm,bins=np.arange(-0.045,0.0451,0.005))
print('hist fc1 row median:'); 
for hh,ee in zip(h,e[:-1]): print('  % .3f..% .3f : %s'%(ee,ee+0.005,'#'*hh))
print('frac pos per fc1 row percentiles', np.percentile((W1>0).mean(1),[0,5,25,50,75,95,100]))
# 2. SVD of W1
U,S,Vt = np.linalg.svd(W1)
print('top singular values', S[:12])
ones = np.ones(128)/np.sqrt(128)
for k in range(6):
    print('sv %d: %.3f  |cos(v,ones)|=%.3f  cos(u, r)=%.3f  cos(u,b1)=%.3f'%(k,S[k],abs(Vt[k]@ones), (U[:,k]@r)/np.linalg.norm(r), (U[:,k]@b1)/np.linalg.norm(b1)))
print('norm of W1@ones (uniform component):', np.linalg.norm(W1@ones), ' vs typical random direction:', np.sqrt((W1**2).sum()/128))
# column-wise leave-one-out correlation with row-mean
loo = []
for l in range(128):
    rl = (W1.sum(1)-W1[:,l])/127
    loo.append(np.corrcoef(W1[:,l],rl)[0,1])
loo = np.array(loo)
print('LOO corr of each fc1 column with row-mean: percentiles', np.percentile(loo,[0,5,25,50,75,95,100]), 'frac>0', (loo>0).mean())
# 3. fc2 row correlations (raw and column-centered)
C = np.corrcoef(W2[order])
print('fc2 row corr (order A:0,1,3,10 | B:2,4,7,9 | C:5,6,8,11)')
print(C)
W2c = W2 - W2.mean(0,keepdims=True)
Cc = np.corrcoef(W2c[order])
print('column-centered fc2 row corr'); print(Cc)
# 4. regression of r and b1 on fc2 rows
X = np.concatenate([W2.T, np.ones((128,1))],1)
for nm,y in [('fc1 rowmean',r),('fc1_b',b1)]:
    beta,res,rk,sv = np.linalg.lstsq(X,y,rcond=None)
    pred = X@beta
    print(nm,'R2=%.3f'%(1-((y-pred)**2).sum()/((y-y.mean())**2).sum()))
    for c in order: print('   %-10s beta % .3f'%(names[c],beta[c]))
# 5. top units per class
for c in order:
    idx = np.argsort(-W2c[c])[:12]
    print('%-10s top units: mean r=% .4f  mean b1=% .4f | r:'%(names[c], r[idx].mean(), b1[idx].mean()), np.round(r[idx],3))
# all-ones linear response
print('Q[c]=sum_i W2[c,i]*r_i :', np.round(W2@r,4)[order])
print('Qb[c]=sum_i W2[c,i]*b1_i:', np.round(W2@b1,4)[order])
