# WHY: Calculate weight-only suppression and sign-stability scores; no network execution or activation fitting.
import numpy as np
from scipy.stats import rankdata
for p in ['A','B']:
    c=W[p+'_conv6_w'].reshape(128,-1)
    d=c-W['base_conv6_w'].reshape(128,-1)
    # Coordinatewise median isolates the broad suppressive update from large task-specific rows.
    suppress=np.median(d,axis=0)
    suppress/=np.linalg.norm(suppress)
    cos=d@suppress/(np.linalg.norm(d,axis=1)+1e-15)
    resid=np.linalg.norm(d-np.outer(d@suppress,suppress),axis=1)
    f=W[p+'_fc1_w']; o=W[p+'_fc2_w']; o=o-o.mean(0)
    core=np.maximum(f.sum(0),0)*np.maximum(np.linalg.norm(c,axis=1)**2-
                                              np.linalg.norm(W['base_conv6_w'].reshape(128,-1),axis=1)**2,0)
    core/=np.linalg.norm(core)
    margin=f@core
    orth=np.sqrt(np.maximum(np.sum(f*f,axis=1)-margin**2,0))
    angle=margin/(orth+1e-12)
    print('\n',p)
    print('suppression cos sorted',[(int(i),round(float(cos[i]),3)) for i in np.argsort(cos)])
    print('orthogonal update sorted',[(int(i),round(float(resid[i]),3)) for i in np.argsort(resid)[::-1]])
    print('weight-derived core',[(int(i),round(float(core[i]),3)) for i in np.argsort(core)[-15:][::-1]])
    print('fc1 signed angle quantiles',np.quantile(angle,[0,.1,.25,.5,.75,.9,1]))
    print('fc1 largest positive angles',[(int(i),round(float(angle[i]),3)) for i in np.argsort(angle)[-72:][::-1]])
    print('fc1 negative angles',[(int(i),round(float(angle[i]),3)) for i in np.argsort(angle) if angle[i]<0])
