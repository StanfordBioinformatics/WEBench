# WHY: Normalize fc2 weight distributions and compare upper/lower tails, separating class weight scale from potential additive shifts.
import numpy as np
from scipy.stats import skew, kurtosis
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
qs=np.quantile(V,[0,.02,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.98,1],axis=1).T
print('class mean std skew kurtosis tails q0,q2,q5,q10,q20,q30,q40,q50,q60,q70,q80,q90,q95,q98,q100')
for i in range(12):
    print(i, np.round([V[i].mean(),V[i].std(),skew(V[i]),kurtosis(V[i])],4), qs[i])
print('mean + k*std for k .2,.3,.4,.5')
for k in [.2,.3,.4,.5]:
    print(k,V.mean(1)+k*V.std(1))
print('fit sorted row weights to pooled template (weight-to-weight only)')
S=np.sort(V,axis=1)
template=np.median((S-S.mean(1,keepdims=True))/S.std(1,keepdims=True),axis=0)
for i in range(12):
    c=np.linalg.lstsq(np.column_stack([np.ones(128),template]),S[i],rcond=None)[0]
    print(i,c,'rms',np.std(S[i]-c[0]-c[1]*template))
print('Pairwise sorted-weight differences within groups (mean, std)')
for G in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
    for ii,i in enumerate(G):
        for j in G[ii+1:]:
            print(i,j, (S[i]-S[j]).mean(),(S[i]-S[j]).std())
print('row weight stats excluding strongly negative fc1 row-sums:')
for cutoff in [-3,-2,-1,0]:
    J=A.sum(1)>cutoff
    print('cutoff',cutoff,'N',J.sum())
    print('mean',V[:,J].mean(1))
    print('std',V[:,J].std(1))
