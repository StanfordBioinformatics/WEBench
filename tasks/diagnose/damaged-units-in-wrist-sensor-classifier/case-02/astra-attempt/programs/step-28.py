# WHY: Fit compact, weight-only models for low-frequency coefficients and biases, including the recovered initialization as a predictor.
import numpy as np,itertools
from scipy.fft import dct
z=np.load('/work/source.npz');q=np.load('/work/initial.npz');s=np.load('/work/stat_features.npz')
good=np.array([0,1,2,3,5,8,9,10,11]);bad=np.array([4,6,7])
X0=dct(q['W1'].reshape(12,2,48),norm='ortho',axis=-1)
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
names=list(s['names']);X=s['X'].copy()
extra={}
for m,mn in enumerate(['HR','ST']):
    for k in range(6):extra['init_'+mn+str(k)]=X0[:,m,k]
extra['init_bias']=q['b1']
extra['dBnorm']=np.linalg.norm(z['W2']-q['W2'],axis=0)
extra['Bnormgain']=np.sum(z['W2']**2-q['W2']**2,axis=0)
extra['dB_db2']=(z['W2']-q['W2']).T@(z['b2']-q['b2'])
names+=list(extra);X=np.column_stack([X,*extra.values()])
mu=X[good].mean(axis=0);sd=X[good].std(axis=0);Xs=(X-mu)/sd
targets={'HRmean':Y[:,0,0],'STmean':Y[:,1,0],'HRslope':Y[:,0,1],'STslope':Y[:,1,1],
         'HRquad':Y[:,0,2],'STquad':Y[:,1,2],'bias':z['b1']}
pools={
 'HRmean':['init_HR0','init_ST0','P_PC0','Bpos_CTb3','Bnegmean','Bnormgain'],
 'STmean':['init_ST0','init_HR0','Pnorm','P_PC1','P_PC2','Bpos_Cmean','Bpos_CTDmean','center_0','dB_db2'],
 'HRslope':['init_HR1','init_ST1','init_HR0','B_b2sq','Bpos_Ccolnorm','B_Cmean','Bpos_CTDmean','dBnorm'],
 'STslope':['init_ST1','init_HR1','B_Ccolnorm','Bpos_Ccolnorm','P_PC2','P_PC4','dBnorm','Bnormgain'],
 'HRquad':['init_HR2','init_ST2','Bnorm','dBnorm','P_PC2','P_PC3','P_PC4','P_PC5'],
 'STquad':['init_ST2','init_HR2','Bnorm','dBnorm','P_PC2','P_PC3','P_PC4','P_PC5'],
 'bias':['init_bias','init_HR0','init_ST0','Bnorm','Bneg_Cmean','Bpos_absb2','Bneg_absb2','Pnorm','P_PC0','dBnorm']
}
res={}
for key,yy in targets.items():
    rr=[]
    for size in [1,2,3]:
        for ns in itertools.combinations(pools[key],size):
            ix=[names.index(n) for n in ns]
            F=np.column_stack([np.ones(12),Xs[:,ix]]);Fg=F[good]
            for ridge in [.03,.1,.3,1,3]:
                inv=np.linalg.inv(Fg.T@Fg+np.diag([0]+[ridge]*size))
                H=Fg@inv@Fg.T
                errs=(yy[good]-H@yy[good])/(1-np.diag(H))
                pred=F[bad]@inv@Fg.T@yy[good]
                rr.append((float(np.mean(errs**2)),ns,ridge,pred.copy()))
    rr.sort(key=lambda r:r[0]);res[key]=rr
    print('\n',key)
    for r in rr[:10]:print(r)
np.savez('/work/compact_repair_models.npz',results=np.array(res,dtype=object),X=X,names=np.array(names),
         good=good,bad=bad,Y=Y,X0=X0)
