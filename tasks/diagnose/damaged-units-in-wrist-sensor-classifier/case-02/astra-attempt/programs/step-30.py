# WHY: Compare candidate weight reconstructions and their held-out weight errors, without running any network.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
a=np.load('/work/anchored_cv.npz',allow_pickle=True);f=np.load('/work/combined_features.npz')
res=a['results'].item();base=a['base'];good=a['good'];bad=a['bad']
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
def predict(conf):
    name,center,norm,power,ridge=conf
    F=f[name];F=F-F.mean(axis=0) if center else F
    F=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-10)**norm
    K=F@F.T;K/=np.trace(K)/12+1e-12
    s,u=np.linalg.eigh(K);K=(u*np.maximum(s,1e-10)**power)@u.T;K/=np.trace(K)/12;K+=1
    co=np.linalg.solve(K[np.ix_(good,good)]+ridge*np.eye(len(good)),K[np.ix_(good,bad)]).T
    return base[bad]+np.einsum('ji,imk->jmk',co,Y[good]-base[good]),co
groups={'HRmean':(0,0),'STmean':(1,0),'HRslope':(0,1),'STslope':(1,1),'HRquad':(0,2),'STquad':(1,2)}
print('bad indices',bad)
print('base low coefficients\n',base[bad,:,:5])
for key,(m,k) in groups.items():
    print('\n',key)
    seen=set(); count=0
    for score,conf in res[key]:
        fam=conf[0]
        if fam in seen:continue
        seen.add(fam)
        pred,co=predict(conf)
        print('cv',round(score,6),'family',fam,'prediction',np.round(pred[:,m,k],4),'coefficient norms',np.round(np.linalg.norm(co,axis=1),3))
        count+=1
        if count>=8:break
print('\nInitial biases',q['b1'][bad])
compact=np.load('/work/compact_repair_models.npz',allow_pickle=True)['results'].item()
print('compact bias predictions',compact['bias'][:5])
