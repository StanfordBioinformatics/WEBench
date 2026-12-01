# WHY: Cross-validate structured regressions from initial weight patches to final weight rows; every target and feature is a weight-derived quantity.
import numpy as np
from scipy.fft import dct
from scipy.linalg import solve
z=np.load('/work/source.npz');q=np.load('/work/initial.npz');sf=np.load('/work/stat_features.npz')
good=np.array([0,1,2,3,5,8,9,10,11]);bad=np.array([4,6,7])
A0=q['W1'].reshape(12,2,48);A=z['W1'].reshape(12,2,48)
X=A0-A0.mean(axis=2,keepdims=True);Y=A-A.mean(axis=2,keepdims=True)
dBnorm=np.linalg.norm(z['W2']-q['W2'],axis=0)
stats={n:sf['X'][:,i] for i,n in enumerate(sf['names'])}
rawgroups={'constant':np.zeros((12,0)),
           'update_norm':dBnorm[:,None],
           'outgoing_norm':stats['Bnorm'][:,None],
           'mean_update':np.column_stack([stats['Bmean'],dBnorm]),
           'class2':np.column_stack([stats['P_PC0'],stats['P_PC1']]),
           'column_stats':np.column_stack([stats['B_Ccolnorm'],stats['B_Cmean']]),
           'initial_means':A0.mean(axis=2)}
groups={}
for name,S in rawgroups.items():
    if S.shape[1]:S=(S-S[good].mean(axis=0))/np.maximum(S[good].std(axis=0),1e-9)
    groups[name]=np.column_stack([np.ones(12),S])
results=[];saved={}
for radius in [1,3,6]:
    pad=np.pad(X,((0,0),(0,0),(radius,radius)),mode='reflect')
    patch=np.stack([pad[:,:,i:i+48].transpose(0,2,1) for i in range(2*radius+1)],axis=-1).reshape(12,48,-1)
    for gn,S in groups.items():
        main=(patch[:,:,:,None]*S[:,None,None,:]).reshape(12,48,-1)
        for additive in [0,3]:
            F=main.copy()
            if additive:
                t=np.arange(48)
                basis=np.cos(np.pi*(t[:,None]+.5)*np.arange(1,additive+1)[None,:]/48)
                ad=(basis[None,:,:,None]*S[:,None,None,:]).reshape(12,48,-1)
                F=np.concatenate([F,ad],axis=-1)
            # Exclude DC so row means are reconstructed separately.
            F=dct(F,axis=1,norm='ortho')[:,1:,:]
            YY=dct(Y,axis=2,norm='ortho')[:,:,1:].transpose(0,2,1)
            for wt in [0,1]:
                fw=1/(np.arange(1,48)+1)**(wt/2)
                for ridge in [.01,.1,1,10]:
                    preds=[]
                    for j in good:
                        tr=good[good!=j]
                        ff=(F[tr]*fw[None,:,None]).reshape(-1,F.shape[2])
                        yy=(YY[tr]*fw[None,:,None]).reshape(-1,2)
                        scale=np.sqrt((ff**2).mean(axis=0))+1e-8
                        ff=ff/scale
                        coef=solve(ff.T@ff+ridge*len(ff)*np.eye(ff.shape[1]),ff.T@yy,assume_a='pos')
                        pp=(F[j]/scale)@coef
                        preds.append(pp)
                    err=(np.array(preds)-YY[good])**2
                    score=err.mean();low=err[:,:3].mean()
                    wscore=(err/(np.arange(1,48)+1)[None,:,None]).mean()
                    conf=(radius,gn,additive,wt,ridge)
                    results.append((score,low,wscore,conf))
                    saved[str(conf)]=np.array(preds)
print('best full non-DC')
for r in sorted(results)[:12]:print(r)
print('best weighted non-DC')
for r in sorted(results,key=lambda r:r[2])[:12]:print(r)
print('best low non-DC')
for r in sorted(results,key=lambda r:r[1])[:12]:print(r)
np.savez('/work/patch_cv.npz',results=np.array(results,dtype=object),good=good,bad=bad)
np.savez('/work/patch_predictions.npz',**saved)
