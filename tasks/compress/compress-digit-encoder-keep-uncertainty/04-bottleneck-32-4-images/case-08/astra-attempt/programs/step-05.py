# WHY: Analyze only EXECUTE-returned network outputs; do not run any network or fit weights.
import numpy as np
p=np.load('/work/pass_1.npz')
print('Result keys:',p.files)
X=np.load('/work/cal.npy')
mt,lt=p['source__mean'],p['source__logvar']
print('Source logvars:',np.round(lt,3))
rt=np.sum((X-p['source__decoded'])**2,axis=1)
print('Source deterministic reconstruction errors:',rt)
for name in ['baseline','input_metric','head_metric']:
    m,l=p[name+'__mean'],p[name+'__logvar']
    K=np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16
    r=np.sum((X-p[name+'__decoded'])**2,axis=1)
    print(name,'K:',K,'mean',K.mean(),
          'deterministic reconstruction difference',r-rt,
          'relative mean difference',(r-rt).mean()/rt.mean())
    print('mean output RMS',np.sqrt(np.mean((m-mt)**2)),
          'logvar output RMS',np.sqrt(np.mean((l-lt)**2)),
          'hidden RMS',np.sqrt(np.mean((p[name+'__hidden']-p['source__hidden'])**2)))
