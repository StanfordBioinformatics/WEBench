# WHY: Evaluate joint low-rank reconstruction of weight residuals, using only initial and final parameter tensors.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
a=np.load('/work/anchored_cv.npz');good=a['good'];bad=a['bad'];baseall=a['base']
X=dct(q['W1'].reshape(12,2,48),norm='ortho',axis=-1)
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
def base(tr):
    out=np.zeros_like(Y)
    for m in range(2):
        for k in range(48):
            ks=np.array([0]) if m==0 and k==0 else np.arange(max(0,k-2),min(48,k+3))
            xx=X[tr,m][:,ks].ravel(); yy=Y[tr,m][:,ks].ravel()
            if m==0 and k==0:
                c=np.linalg.lstsq(np.column_stack([xx,np.ones(len(xx))]),yy,rcond=None)[0]
                out[:,m,k]=c[0]*X[:,m,k]+c[1]
            else:out[:,m,k]=X[:,m,k]*(xx@yy)/(xx@xx+1e-12)
    return out
features={}
paths=['features','nonlinear_features','update_features','mixed_path_features']
wanted={'features':['DCB','CB','DCnormB','D_Cneg_B','D_Cpos_B','CnegB'],
        'nonlinear_features':['Cnorm_B_signedsquare','C_B_signedsquare','Cnorm_B_cube','B_square','Cnorm_B_abs','C_B_pos'],
        'update_features':['I_dB','dC_dB','dDdC_dB','dDC_dB','C_dB'],
        'mixed_path_features':['D1C1B0','D0.5C0.5B1','D0.5C0B0']}
for path in paths:
    f=np.load('/work/'+path+'.npz')
    for n in wanted[path]:features[path+':'+n]=f[n]
weight=np.tile(1/np.sqrt(1+np.arange(48)),2)
folds=[]
for j in good:
    tr=good[good!=j];bb=base(tr)
    R=(Y[tr]-bb[tr]).reshape(len(tr),96)*weight
    _,_,V=np.linalg.svd(R,full_matrices=False)
    folds.append((tr,bb,R,V))
results=[]
for name,F in features.items():
    for norm in [0,1]:
        FF=F-F.mean(axis=0)
        FF=FF/np.maximum(np.linalg.norm(FF,axis=1,keepdims=True),1e-10)**norm
        K=FF@FF.T;K/=np.trace(K)/12+1e-12
        for power in [.5,1,2]:
            s,u=np.linalg.eigh(K);KK=(u*np.maximum(s,1e-10)**power)@u.T
            KK/=np.trace(KK)/12;KK+=1
            for ridge in [.003,.01,.03,.1,.3,1,3,10]:
                for rank in [1,2,3,4,6,8]:
                    preds=[]
                    for pos,j in enumerate(good):
                        tr,bb,R,V=folds[pos]
                        co=np.linalg.solve(KK[np.ix_(tr,tr)]+ridge*np.eye(len(tr)),KK[tr,j])
                        v=V[:rank]
                        rr=(co@R@v.T@v)/weight
                        preds.append(bb[j]+rr.reshape(2,48))
                    e=(np.array(preds)-Y[good])**2
                    weighted=(e.reshape(len(good),96)*weight**2).mean()
                    results.append((weighted,e[:,:,0].mean(),e[:,:,:3].mean(),e.mean(),(name,norm,power,ridge,rank)))
print('best weighted models')
for r in sorted(results)[:15]:print(r)
print('best DC models')
for r in sorted(results,key=lambda r:r[1])[:8]:print(r)
print('baseline weighted',np.mean(((a['basecv']-Y[good]).reshape(len(good),96)*weight)**2))
np.savez('/work/joint_cv.npz',results=np.array(results,dtype=object),weight=weight)
np.savez('/work/joint_features.npz',**features)
