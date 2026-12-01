# WHY: Aggregate EXECUTE-only validation results and confidence intervals.
import numpy as np
N=2.46139150146327
Y=[np.load('/work/pass_1.npz')['source__outputs'],np.load('/work/pass_10.npz')['source__outputs']]
Z=[np.load('/work/pass_6.npz')['m10_corr__outputs'],np.load('/work/pass_11.npz')['m10_corr__outputs']]
for p in range(13,37):
    F=np.load(f'/work/pass_{p}.npz')
    Y.append(F['source__outputs']); Z.append(F['answer__outputs'])
Y=np.concatenate(Y); Z=np.concatenate(Z)
e2=np.mean((Z-Y)**2,axis=1)/N**2
same=Y.argmax(1)==Z.argmax(1); n=len(Y); z=1.96
def wilson(k):
    p=k/n
    a=(p+z*z/(2*n))/(1+z*z/n)
    b=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return float(a-b),float(a+b)
print('n',n,'relative RMS',np.sqrt(e2.mean()),
      'RMS upper',np.sqrt(e2.mean()+z*e2.std(ddof=1)/np.sqrt(n)))
print('agreement',same.sum(),'Wilson interval',wilson(same.sum()))
print('tail count',np.sum(e2>.01),'Wilson interval',wilson(np.sum(e2>.01)))
print('max error',np.sqrt(e2.max()),'error quantiles',np.quantile(np.sqrt(e2),[.5,.9,.95,.99,1]))
print('class disagreement indices',np.flatnonzero(~same))
assert all(np.array_equal(np.load('/work/answer.npz')[k],np.load('/work/m10_corr.npz')[k])
           for k in ('V','d','C','e'))
