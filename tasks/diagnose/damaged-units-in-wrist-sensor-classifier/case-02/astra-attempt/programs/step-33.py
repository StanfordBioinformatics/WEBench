# WHY: Analyze correlations between parameter updates and incoming-weight summaries, without computing activations.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
B=z['W2'];B0=q['W2'];dB=B-B0;C=z['W3'];C0=q['W3'];dC=C-C0
good=np.array([0,1,2,3,5,8,9,10,11]);bad=np.array([4,6,7])
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
T=np.column_stack([Y[:,:,0],Y[:,:,1],z['b1'],z['b1']-q['b1']])
features={}
vecs={'b2':z['b2'],'b20':q['b2'],'db2':z['b2']-q['b2'],
      'CTdb3':C.T@(z['b3']-q['b3']),'C0Tdb3':C0.T@(z['b3']-q['b3']),
      'dCTb3':dC.T@z['b3'],'dCTdb3':dC.T@(z['b3']-q['b3']),
      'dCnorm':np.linalg.norm(dC,axis=0),'dCmean':dC.mean(axis=0),
      'b2sign':np.sign(z['b2']),'db2sign':np.sign(z['b2']-q['b2'])}
for bn,M in [('B',B),('B0',B0),('dB',dB),('dBpos',np.maximum(dB,0)),('dBneg',np.minimum(dB,0))]:
    features[bn+'_mean']=M.mean(axis=0)
    features[bn+'_norm']=np.linalg.norm(M,axis=0)
    for vn,v in vecs.items():
        features[bn+'_'+vn]=M.T@v
        if vn in ['db2','CTdb3']:
            features[bn+'_'+vn+'_cos']=(M.T@v)/np.maximum(np.linalg.norm(M,axis=0)*np.linalg.norm(v),1e-10)
features['dB_B0']=np.sum(dB*B0,axis=0)
features['dB_B']=np.sum(dB*B,axis=0)
names=np.array(list(features));X=np.column_stack(list(features.values()))
corr=np.array([[np.corrcoef(X[good,k],T[good,j])[0,1] for j in range(T.shape[1])] for k in range(X.shape[1])])
for j,tn in enumerate(['HRmean','STmean','HRslope','STslope','bias','delta_bias']):
    print('\n',tn)
    for k in np.argsort(-np.abs(corr[:,j]))[:12]:
        print(names[k],round(corr[k,j],4))
print('dB-db2 cosine:',features['dB_db2_cos'])
print('B0-db2:',features['B0_db2'])
np.savez('/work/optimizer_features.npz',X=X,names=names,T=T,good=good,bad=bad)
