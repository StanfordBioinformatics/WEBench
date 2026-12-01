# WHY: Measure output-weight role contrasts against class-symmetric weight statistics, to assess whether a nonuniform output correction is justified.
import numpy as np
Z=np.load('/work/saturated_model.npz')
A=W['fc1_w']; B=W['fc2_w']; u=Z['u']; delta=Z['delta']
Ar=A-u[:,None]; B0=B+delta[:,None]
src=[0,4,5,8,9,11]; dst=[3,10]; ref=[1,2,6,7]
stats={
    'fc1_centered_norm':np.linalg.norm(A-A.mean(1,keepdims=True),axis=1),
    'repaired_fc1_mean':Ar.mean(1),
    'repaired_fc1_norm':np.linalg.norm(Ar,axis=1),
    'output_centered_norm':np.linalg.norm(B0-B0.mean(0),axis=0),
    'output_common':B0.mean(0),
}
print('Weight-statistic quantiles')
for k,v in stats.items():
    print(k,np.round(np.quantile(v,[0,.1,.5,.9,1]),5))
print('Regression coefficients per unit change of each statistic')
for k,v in stats.items():
    vv=v-v.mean()
    coeff=B@vv/(vv@vv)
    print(k,'source/target/reference mean slopes',
          np.round([coeff[src].mean(),coeff[dst].mean(),coeff[ref].mean()],5),
          'reference slope std',round(coeff[ref].std(),5),
          'all class slopes',np.round(coeff,4))
# Joint model, using only incoming-weight summaries (not outgoing row norms).
S=np.stack([stats['fc1_centered_norm'],stats['repaired_fc1_mean']],1)
S=(S-S.mean(0))/S.std(0)
X=np.c_[np.ones(128),S]
coef=np.linalg.lstsq(X,B.T,rcond=None)[0].T
print('Joint output-weight model (intercept, incoming norm, repaired mean)')
print(np.round(coef,5))
print('Role-minus-reference coefficients')
for ix in [src,dst]:
    print(np.round(coef[ix].mean(0)-coef[ref].mean(0),6))
