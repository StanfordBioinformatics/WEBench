# WHY: Cross-validate an initialization-anchored reconstruction with residual interpolation based solely on weight descriptors.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz'); q=np.load('/work/initial.npz')
good=np.array([0,1,2,3,5,8,9,10,11]);bad=np.array([4,6,7])
X=dct(q['W1'].reshape(12,2,48),norm='ortho',axis=-1)
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
def base(tr):
    out=np.zeros_like(Y)
    for m in range(2):
        for k in range(48):
            ks=np.array([0]) if m==0 and k==0 else np.arange(max(0,k-2),min(48,k+3))
            xx=X[tr,m][:,ks].ravel();yy=Y[tr,m][:,ks].ravel()
            if m==0 and k==0:
                coef=np.linalg.lstsq(np.column_stack([xx,np.ones(len(xx))]),yy,rcond=None)[0]
                out[:,m,k]=coef[0]*X[:,m,k]+coef[1]
            else:
                out[:,m,k]=X[:,m,k]*(xx@yy)/(xx@xx+1e-12)
    return out
baseall=base(good)
folds=[base(good[good!=j]) for j in good]
basecv=np.array([v[j] for v,j in zip(folds,good)])
print('base CV errors by modality, frequency 0:8')
print(np.round(np.mean((basecv-Y[good])**2,axis=0)[:,:8],5))
features={}
for path in ['/work/features.npz','/work/nonlinear_features.npz','/work/update_features.npz']:
    f=np.load(path)
    for k in f.files:features[path.split('/')[-1]+':'+k]=f[k]
sf=np.load('/work/stat_features.npz')
S=sf['X']; S=(S-S.mean(axis=0))/np.maximum(S.std(axis=0),1e-10)
features['summaries']=S
for n in [1,2,4,8,16,48]:
    features['initialDCT'+str(n)]=X[:,:,:n].reshape(12,-1)
features['initial_bias']=q['b1'][:,None]
groups={'HRmean':(0,[0]),'STmean':(1,[0]),'HRslope':(0,[1]),'STslope':(1,[1]),
        'HRquad':(0,[2]),'STquad':(1,[2]),'HR3to7':(0,list(range(3,8))),
        'ST3to7':(1,list(range(3,8))),'HRhigh':(0,list(range(8,48))),'SThigh':(1,list(range(8,48)))}
results={k:[] for k in groups}
for name,F in features.items():
    for center in [False,True]:
        FF=F-F.mean(axis=0) if center else F
        for normalize in [0,1]:
            Fn=FF/np.maximum(np.linalg.norm(FF,axis=1,keepdims=True),1e-10)**normalize
            K=Fn@Fn.T;K/=np.trace(K)/12+1e-12
            for power in [.5,1,2]:
                s,u=np.linalg.eigh(K);K1=(u*np.maximum(s,1e-10)**power)@u.T
                K1/=np.trace(K1)/12;KK=K1+1
                for ridge in [.01,.03,.1,.3,1,3,10]:
                    preds=[]
                    for pos,j in enumerate(good):
                        tr=good[good!=j];bb=folds[pos]
                        co=np.linalg.solve(KK[np.ix_(tr,tr)]+ridge*np.eye(len(tr)),KK[tr,j])
                        pred=bb[j]+np.einsum('i,imk->mk',co,Y[tr]-bb[tr])
                        preds.append(pred)
                    pp=np.array(preds)
                    for key,(m,ks) in groups.items():
                        err=np.mean((pp[:,m][:,ks]-Y[good,m][:,ks])**2)
                        results[key].append((float(err),(name,center,normalize,power,ridge)))
for key,(m,ks) in groups.items():
    results[key].sort(key=lambda t:t[0])
    print('\n',key,'base',np.mean((basecv[:,m][:,ks]-Y[good,m][:,ks])**2))
    for r in results[key][:5]:print(r)
np.savez('/work/anchored_cv.npz',results=np.array(results,dtype=object),base=baseall,basecv=basecv,good=good,bad=bad)
np.savez('/work/combined_features.npz',**features)
