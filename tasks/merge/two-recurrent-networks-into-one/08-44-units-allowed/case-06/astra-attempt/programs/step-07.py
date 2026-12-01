# WHY: Evaluate already-built candidates using EXECUTE results, without changing weights.
import numpy as np
P=np.load('/work/pass_1.npz')
for p in ['A','B']:
    rest=np.load('/work/structure_'+p+'.npz')['rest']
    h=P[p+'__state'][:,:,rest]
    print(p,'constant-gate state max',np.max(abs(h)),
          'RMS',np.sqrt(np.mean(h*h)))
for name in ['standard','marginal','temporal']:
    print('\n',name)
    for p,sl in [('A',slice(0,4)),('B',slice(4,8))]:
        for label,ts in [('E',slice(None)),('F',slice(192,256))]:
            y=P[p+'__outputs'][:,ts]
            yh=P[name+'__outputs'][:,ts,sl]
            num=np.sum((yh-y)**2)
            den=np.sum((y-y.mean(axis=(0,1)))**2)
            perchannel=np.sqrt(np.sum((yh-y)**2,axis=(0,1))/np.sum((y-y.mean(axis=(0,1)))**2,axis=(0,1)))
            print(p,label,np.sqrt(num/den),'per-channel',perchannel,
                  'max absolute error',np.max(abs(yh-y)))
