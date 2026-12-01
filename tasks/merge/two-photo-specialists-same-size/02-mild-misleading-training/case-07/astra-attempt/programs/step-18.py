# WHY: Use weight products to measure class-relevant downstream drift, independently of network behavior.
import numpy as np
for p in ['A','B']:
    o=W[p+'_fc2_w']-W[p+'_fc2_w'].mean(0,keepdims=True)
    df=W[p+'_fc1_w']-W['base_fc1_w']
    projected=o@df
    norms=np.linalg.norm(projected,axis=0)
    current=np.linalg.norm(o@W[p+'_fc1_w'],axis=0)
    print('\n',p,'projected update quantiles',np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
    print('projected update ranking',[(int(i),round(float(norms[i]),3)) for i in np.argsort(norms)[::-1]])
    print('largest current effective columns',[(int(i),round(float(current[i]),3)) for i in np.argsort(current)[-24:][::-1]])
