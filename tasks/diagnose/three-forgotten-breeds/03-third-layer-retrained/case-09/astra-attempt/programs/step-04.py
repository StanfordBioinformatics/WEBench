# WHY: Separate overlapping class weight directions and inspect bias-adjusted conv3 inhibition.
import numpy as np
w=np.load('/work/weights.npz')
p=np.load('/work/paths.npz'); s=np.load('/work/c3stats.npz')
C=w['conv3_w'].reshape(96,-1)
b=w['conv3_b']
v=-C.sum(1)
# All regressions below are between supplied weight tensors and weight-derived statistics.
B=np.stack([np.ones(96),b],1)
res=v-B@np.linalg.lstsq(B,v,rcond=None)[0]
print('bias/negative weight-sum correlation',np.corrcoef(b,v)[0,1])
metrics={'negative_sum':v,'bias_adjusted':res,
         'threshold_025':.25*v-b,'threshold_04':.4*v-b,
         'negative_sum_norm':v/np.linalg.norm(C,axis=1),
         'norm':np.linalg.norm(C,axis=1)}
for key in ['0_raw','0.1_raw','0.5_raw','1.0_raw','posmat']:
    D=p[key].copy()
    D-=D.mean(1,keepdims=True)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print('\nPATH',key,'class Gram eig',np.round(np.linalg.eigvalsh(D@D.T)[::3],2))
    for mk,t in metrics.items():
        t=(t-t.mean())/t.std()
        print(mk,'projection',np.round(D@t,2))
        if mk in ['bias_adjusted','threshold_04','norm']:
            for ridge in [.1,1.,3.]:
                coef=np.linalg.solve(D@D.T+ridge*np.eye(16),D@t)
                print(' ridge',ridge,'coef',np.round(coef,2),'top',np.argsort(coef)[-5:][::-1])
