# WHY: Evaluate compact parameter-update regressions for missing low-frequency weights and biases, using weights only.
import numpy as np,itertools
from scipy.fft import dct
z=np.load('/work/source.npz');q=np.load('/work/initial.npz')
o=np.load('/work/optimizer_features.npz');s=np.load('/work/stat_features.npz')
good=o['good'];bad=o['bad']
X0=dct(q['W1'].reshape(12,2,48),norm='ortho',axis=-1)
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
features={n:o['X'][:,i] for i,n in enumerate(o['names'])}
features.update({n:s['X'][:,i] for i,n in enumerate(s['names'])})
for m,mn in enumerate(['HR','ST']):
    for k in range(4):features['init_'+mn+str(k)]=X0[:,m,k]
features['init_bias']=q['b1']
targets={'HRmean':Y[:,0,0],'STmean':Y[:,1,0],'HRslope':Y[:,0,1],'STslope':Y[:,1,1],
         'bias':z['b1'],'delta_bias':z['b1']-q['b1']}
pools={
 'HRmean':['init_HR0','init_ST0','B0_CTdb3','dBneg_b20','B0_db2','P_PC0','Bnegmean'],
 'STmean':['init_ST0','init_HR0','dB_CTdb3_cos','dB_dCTb3','dB_b20','dBneg_CTdb3_cos','P_PC1','P_PC2','Pnorm','Bpos_Cmean'],
 'HRslope':['init_HR1','init_ST1','dB_B0','dBneg_dCnorm','dBneg_C0Tdb3','dB_dCmean','B_b2','P_PC2'],
 'STslope':['init_ST1','init_HR1','dB_mean','dB_dCnorm','dB_dCmean','P_PC2','P_PC4','Bpos_Ccolnorm'],
 'bias':['init_bias','init_HR0','init_ST0','dBneg_dCTb3','dB_b20','dBneg_b20','B0_CTdb3','Bneg_Cmean','Bpos_absb2','Bneg_absb2'],
 'delta_bias':['init_bias','init_HR0','init_ST0','dBneg_dCTdb3','dBneg_CTdb3_cos','dB_CTdb3','dB_b20','dB_dCmean','dBpos_mean']
}
results={}
for key,yy in targets.items():
    rr=[]
    for sz in [1,2,3]:
        for ns in itertools.combinations(pools[key],sz):
            X=np.column_stack([features[n] for n in ns])
            X=(X-X[good].mean(axis=0))/np.maximum(X[good].std(axis=0),1e-10)
            F=np.column_stack([np.ones(12),X]);Fg=F[good]
            for ridge in [.03,.1,.3,1,3]:
                inv=np.linalg.inv(Fg.T@Fg+np.diag([0]+[ridge]*sz));H=Fg@inv@Fg.T
                loo=(yy[good]-H@yy[good])/(1-np.diag(H))
                coef=F[bad]@inv@Fg.T
                pred=coef@yy[good]
                if key=='delta_bias':pred+=q['b1'][bad]
                leverage=(coef**2).sum(axis=1)
                rr.append((float(np.mean(loo**2)),ns,ridge,pred,leverage))
    rr.sort(key=lambda r:r[0]);results[key]=rr
    print('\n',key)
    for r in rr[:10]: print(r)
np.savez('/work/update_compact_models.npz',results=np.array(results,dtype=object),good=good,bad=bad)
np.savez('/work/all_summary_features.npz',names=np.array(list(features)),X=np.column_stack(list(features.values())))
