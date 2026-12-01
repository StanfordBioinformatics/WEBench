# WHY: Validate bias-update and low-rank forward weight-alignment estimators against intact stored weights.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
up=np.load('/work/update_bias_features.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('Bias update regression, held-out weight RMSE')
brecords=[]
for name in up.files:
    X=np.c_[np.ones(12),up[name]]
    for prior in [0,.5,1]:
        target=z['b1']-prior*ini['b1']
        P=[]
        for j in good:
            tr=good[good!=j]
            coef=np.linalg.lstsq(X[tr],target[tr],rcond=None)[0]
            P.append(prior*ini['b1'][j]+X[j]@coef)
        coef=np.linalg.lstsq(X[good],target[good],rcond=None)[0]
        pb=prior*ini['b1'][bad]+X[bad]@coef
        err=np.mean((np.array(P)-z['b1'][good])**2)
        brecords.append((err,name,prior,pb,np.array(P),coef))
for r in sorted(brecords,key=lambda r:r[0])[:10]:print(r[:4], 'coef',r[5])
np.savez('/work/update_bias_cv.npz',mse=np.array([r[0] for r in brecords]),
         names=np.array([str(r[1:3]) for r in brecords]),
         pred=np.array([r[3] for r in brecords]),loo=np.array([r[4] for r in brecords]))
f=np.load('/work/DC_features.npz')
features={k:f[k] for k in f.files if k!='Y'}
B=z['W2'];B0=ini['W2']
V4=z['W4']-z['W4'].mean(axis=0)
for bname,Bb in [('initial',B0),('average',(B+B0)/2),('final',B)]:
    features['path/'+bname]=(V4@z['W3']@Bb).T
    features['delta/'+bname]=((z['W4']-ini['W4'])@(z['W3']-ini['W3'])@Bb).T
records=[]
for name,F in features.items():
    F=F-F.mean(axis=0)
    U,s,V=np.linalg.svd(F,full_matrices=False)
    for whiten in [0,.5,1]:
        X=U*s[None,:]**(1-whiten)
        for ntarget in [2,3]:
            for ridge in [0,.01,.1,1]:
                P=[]
                def predict(tr,te):
                    ym=Y[tr,:ntarget].mean(axis=0);xm=X[tr].mean(axis=0)
                    yy=Y[tr,:ntarget]-ym;xx=X[tr]-xm
                    L=np.linalg.solve(yy.T@yy+ridge*np.eye(ntarget),yy.T@xx)
                    yp=ym+(X[te]-xm)@np.linalg.pinv(L)
                    return yp
                for j in good:P.append(predict(good[good!=j],[j])[0])
                P=np.array(P)
                mse=np.mean((P-Y[good,:ntarget])**2,axis=0)
                pb=predict(good,bad)
                records.append(((name,whiten,ntarget,ridge),mse,P,pb))
for out in [0,1]:
    order=sorted(range(len(records)),key=lambda k:records[k][1][out])
    print('Forward alignment output',out)
    for k in order[:10]:
        r=records[k];print(r[0],np.sqrt(r[1][out]),r[3][:,out])
np.savez('/work/forward_dc_cv.npz',names=np.array([str(r[0]) for r in records]),
         mse=np.array([np.pad(r[1],(0,3-len(r[1])),constant_values=np.nan) for r in records]),
         loo=np.array([np.pad(r[2],((0,0),(0,3-r[2].shape[1])),constant_values=np.nan) for r in records]),
         pred=np.array([np.pad(r[3],((0,0),(0,3-r[3].shape[1])),constant_values=np.nan) for r in records]))
