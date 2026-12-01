# WHY: Test class-direction explanations of the conv5 residual over explicit weight-sum scaling assumptions.
import numpy as np,itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz'); ds=np.load('/work/class_directions.npz')
b=w['conv5_b']; s=w['conv5_w'].sum((1,2,3))
print('s versus b regression:',np.polyfit(b,s,1), 'sd', np.std(s))
sets=list(itertools.combinations(range(16),3))
for key in ['F0C0D0n0','F0C0D1n1','F1C1D1n1','F1C0D0n0']:
    a=ds[key]; a=a-a.mean(1,keepdims=True)
    print('\n',key)
    for m in [.25,.4,.55,.7,.85,1.0]:
        r=b+m*s; r-=r.mean()
        cand=[]
        for ss in sets:
            x,e=nnls(a[list(ss)].T,-r)
            cand.append((e,ss,x))
        cand.sort(key=lambda t:t[0])
        print('scale',m,'residnorm',round(np.linalg.norm(r),2),
              'top',[(round(e,3),ss,np.round(x,2).tolist()) for e,ss,x in cand[:4]])
    print('Free b slope and intercept:')
    for ss in [(0,8,9),(8,9,10),(9,10,11),(8,9,12),(0,9,10),(1,9,11)]:
        A=np.column_stack([b,np.ones(128),a[list(ss)].T])
        coef=np.linalg.lstsq(A,s,rcond=None)[0]
        print(ss,'implied scale',round(-1/coef[0],3),
              'coef',np.round(coef,3),'err',round(np.linalg.norm(s-A@coef),3))
