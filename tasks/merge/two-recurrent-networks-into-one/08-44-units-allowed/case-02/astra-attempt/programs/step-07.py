# WHY: Analyze EXECUTE results only; compare already-built candidates and check the linearity assumption.
import numpy as np
P=np.load('/work/pass_1.npz'); S=np.load('/work/structure.npz')
print('saved arrays',P.files)
for j,p in enumerate(['A','B']):
    y=P[p+'__outputs']; h=P[p+'__state'][...,S[p+'_lin']]
    print(p,'constant-gate state abs percentiles',np.percentile(abs(h),[50,90,99,99.9,100]),
          'output standard deviations',np.std(y,axis=(0,1)))
    for candidate in ['merge_uniform','merge_law']:
        yh=P[candidate+'__outputs'][...,4*j:4*j+4]
        for start,label in [(0,'E'),(192,'F')]:
            a=y[:,start:]; ah=yh[:,start:]
            num=np.sum((a-ah)**2,axis=(1,2))
            den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
            ratio=num.sum()/den.sum()
            infl=(num-ratio*den)/den.mean()
            se=np.std(infl,ddof=1)/np.sqrt(len(num))
            upper=np.sqrt(max(0,ratio+1.96*se))
            print(candidate,p,label,'error',np.sqrt(ratio),'95%-upper',upper,
                  'sequence errors',np.sqrt(num/den))
