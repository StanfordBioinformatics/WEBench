# WHY: Analyze saved EXECUTE measurements for the already-built candidates; this does not fit or alter weights.
import numpy as np
D=np.load('/work/pass_1.npz')
print('Keys',D.files)
for name in ['balanced','answer']:
    print('\nCandidate',name)
    yhat=D[name+'__outputs']
    for p,sl in [('A',slice(0,4)),('B',slice(4,8))]:
        y=D[p+'__outputs']
        for quarter in [False,True]:
            yy=y[:,192:] if quarter else y
            yh=yhat[:,192:,sl] if quarter else yhat[:,:,sl]
            den=np.sum((yy-yy.mean(axis=(0,1)))**2)
            num=np.sum((yh-yy)**2)
            print(p,'F' if quarter else 'E',np.sqrt(num/den),'output_rms',np.sqrt(den/yy.shape[0]/yy.shape[1]))
for p in ['A','B']:
    ana=np.load('/work/linear_analysis.npz')
    s=D[p+'__state'][:,:,ana[p+'_lin']]
    print(p,'linear hidden max',np.max(abs(s)),'rms',np.sqrt(np.mean(s*s)))
print('answer shared hidden max',np.max(abs(D['answer__state'][:,:,30:])))
