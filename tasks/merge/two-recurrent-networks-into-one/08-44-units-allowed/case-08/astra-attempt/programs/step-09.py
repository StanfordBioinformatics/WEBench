# WHY: Compare already-built candidates using EXECUTE outputs; no weight fitting or modification.
import numpy as np
ref=np.load('/work/pass_1.npz');test=np.load('/work/pass_2.npz')
for name in ['merge_white','merge_colored','merge_output','merge_instant']:
    print('\n',name)
    yy=test[name+'__outputs']
    for p,sl in [('A',slice(0,4)),('B',slice(4,8))]:
        y=ref[p+'__outputs'][:4]
        for desc,t in [('E',slice(None)),('F',slice(192,None))]:
            a=y[:,t];pred=yy[:,t,sl]
            num=np.sum((pred-a)**2,axis=(1,2))
            den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
            upper=np.sqrt(max(0,ratio+1.96*se))
            print(p,desc,'error',np.sqrt(ratio),'95% upper',upper,'per-seq numerator',num)
