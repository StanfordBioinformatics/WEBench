# WHY: Compare mixed-initialization weight-path descriptors for reconstructing held-out weight coefficients and biases.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
anc=np.load('/work/anchored_cv.npz');good=anc['good'];bad=anc['bad']
X=dct(q['W1'].reshape(12,2,48),norm='ortho',axis=-1)
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
def base(tr):
    out=np.zeros_like(Y)
    for m in range(2):
        for k in range(48):
            ks=np.array([0]) if m==0 and k==0 else np.arange(max(0,k-2),min(48,k+3))
            xx=X[tr,m][:,ks].ravel();yy=Y[tr,m][:,ks].ravel()
            if m==0 and k==0:
                co=np.linalg.lstsq(np.column_stack([xx,np.ones(len(xx))]),yy,rcond=None)[0]
                out[:,m,k]=co[0]*X[:,m,k]+co[1]
            else:out[:,m,k]=X[:,m,k]*(xx@yy)/(xx@xx+1e-12)
    return out
fold=[base(good[good!=j]) for j in good]
features={}
for lb in [0,.25,.5,.75,1]:
    B=q['W2']+lb*(z['W2']-q['W2'])
    for lc in [0,.5,1]:
        C=q['W3']+lc*(z['W3']-q['W3'])
        features[f'C{lc}B{lb}']=(C@B).T
        for ld in [0,.5,1]:
            D=q['W4']+ld*(z['W4']-q['W4']);D-=D.mean(axis=0)
            features[f'D{ld}C{lc}B{lb}']=(D@C@B).T
groups={'HRmean':(0,0),'STmean':(1,0),'HRslope':(0,1),'STslope':(1,1),'HRquad':(0,2),'STquad':(1,2)}
results={k:[] for k in groups};results['bias']=[];results['delta_bias']=[]
for name,F in features.items():
    for center in [False,True]:
        FF=F-F.mean(axis=0) if center else F
        for norm in [0,1]:
            Fn=FF/np.maximum(np.linalg.norm(FF,axis=1,keepdims=True),1e-10)**norm
            K=Fn@Fn.T;K/=np.trace(K)/12+1e-12
            for power in [.5,1,2]:
                s,u=np.linalg.eigh(K);KK=(u*np.maximum(s,1e-10)**power)@u.T
                KK/=np.trace(KK)/12;KK+=1
                for ridge in [.003,.01,.03,.1,.3,1,3]:
                    pred=[];bp=[];dbp=[]
                    for pos,j in enumerate(good):
                        tr=good[good!=j];bb=fold[pos]
                        co=np.linalg.solve(KK[np.ix_(tr,tr)]+ridge*np.eye(len(tr)),KK[tr,j])
                        pred.append(bb[j]+np.einsum('i,imk->mk',co,Y[tr]-bb[tr]))
                        bp.append(co@z['b1'][tr])
                        dbp.append(q['b1'][j]+co@(z['b1'][tr]-q['b1'][tr]))
                    pred=np.array(pred);conf=(name,center,norm,power,ridge)
                    for key,(m,k) in groups.items():
                        results[key].append((float(np.mean((pred[:,m,k]-Y[good,m,k])**2)),conf))
                    results['bias'].append((float(np.mean((bp-z['b1'][good])**2)),conf))
                    results['delta_bias'].append((float(np.mean((dbp-z['b1'][good])**2)),conf))
for key in results:
    results[key].sort(key=lambda x:x[0]);print('\n',key)
    for r in results[key][:6]:print(r)
np.savez('/work/mixed_path_features.npz',**features)
np.savez('/work/mixed_path_cv.npz',results=np.array(results,dtype=object))
