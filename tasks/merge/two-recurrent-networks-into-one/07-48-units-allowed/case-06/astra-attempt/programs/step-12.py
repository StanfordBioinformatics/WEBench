# WHY: Measure all four errors and confidence bounds from EXECUTE outputs only; no weights are fitted or changed.
import numpy as np
P1=np.load('/work/pass_1.npz')
PA=np.load('/work/pass_2.npz')
PB=np.load('/work/pass_3.npz')
PC=np.load('/work/pass_4.npz')
yh=np.concatenate([P1['answer__outputs'],PC['answer__outputs']],axis=0)
report=[]
for j,p in enumerate(['A','B']):
    extra=(PA if p=='A' else PB)[p+'__outputs']
    y=np.concatenate([P1[p+'__outputs'],extra],axis=0)
    for metric,sl in [('E',slice(None)),('F',slice(192,256))]:
        target=y[:,sl]
        diff=yh[:,sl,j*4:(j+1)*4]-target
        mu=target.mean(axis=(0,1))
        numerator=np.sum(diff**2,axis=(1,2))
        denominator=np.sum((target-mu)**2,axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        influence=(numerator-ratio*denominator)/denominator.mean()
        se=np.std(influence,ddof=1)/np.sqrt(len(numerator))
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        text=f'{metric}_{p}: error={np.sqrt(ratio):.9f}, 95% upper={upper:.9f}, max absolute error={np.max(np.abs(diff)):.9f}'
        print(text); report.append(text)
A=np.load('/work/answer.npz')
print('all finite',all(np.isfinite(A[k]).all() for k in A.files))
print('total parameters',sum(A[k].size for k in A.files))
print('maximum parameter magnitude',max(np.max(np.abs(A[k])) for k in A.files))
print('identical to pre-validation candidate',all(np.array_equal(A[k],np.load('/work/shared16.npz')[k]) for k in A.files))
open('/work/validation_summary.txt','w').write('21 independent sequences; EXECUTE passes 1-4\n'+'\n'.join(report))
