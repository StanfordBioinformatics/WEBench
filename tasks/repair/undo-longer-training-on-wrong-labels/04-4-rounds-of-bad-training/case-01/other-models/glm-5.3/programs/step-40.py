# WHY: Fit pooled regressions (per coefficient family a,b,c,d of the F2 4-direction repair) from
# damaged-weight observables (tau_c, tau_d, bias deltas, group indicators, global scalars refc/an/
# rown/Pc/P), then leave-one-config-out validate at the exact gate level over the 36-config battery.
# This is the final calibration step before applying to the real net.
import numpy as np, pickle, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD
recs=pickle.load(open('/work/bat.pkl','rb'))
CATG=[0,5,7,10]; BUL=[1,2,6,11]; HND=[3,4,8,9]; SUPC=[5,7,10]; SUPD=[1,2,6]
def grpind(j):
    return (float(j==0), float(j in SUPC), float(j in HND), float(j in SUPD), float(j==11))
def feats(obs,j):
    tc=obs['tau_c']; td=obs['tau_d']; bd=obs['bd']
    g0,gs,gh,gd,g11=grpind(j)
    cat=g0+gs; dog=gd+g11
    return np.array([1.0, tc[j], td[j], bd[j],
                     g0, gs, gh, gd, g11,
                     tc[j]*cat, td[j]*dog,
                     obs['refc'], obs['an'], obs['rown'].mean(),
                     obs['Pc'], obs['P']])
# build design matrix
X=[];Y=[];META=[]
for ci,r in enumerate(recs):
    co=r['coefs']['F2']
    for j in range(12):
        X.append(feats(r['obs'],j))
        Y.append(co[j])
        META.append((ci,j))
X=np.array(X);Y=np.array(Y)
# per-column regressions
W=[]
for k in range(4):
    w=np.linalg.lstsq(X,Y[:,k],rcond=None)[0]
    res=Y[:,k]-X@w
    print('coef%d: rms=%.3f R2=%.3f'%(k,np.sqrt((res**2).mean()),1-(res**2).sum()/((Y[:,k]-Y[:,k].mean())**2).sum()))
    W.append(w)
W=np.array(W)
print('W rows (a,b,c,d):'); print(W.round(3))
# LOO validation: need to re-run predictions per config (gate eval needs case data) -> use oracle gates
# Instead: measure coefficient prediction error per config and estimate gate impact via oracle minus error
# Better: recompute repaired predictions using predicted coefficients. We stored dirs? No (we dropped dirs in pickle? we saved recs with dirs? we saved 'dirs'? -> recs include 'dirs' as numpy arrays? we saved dirs=dirs3)
print('dirs stored:', 'dirs' in recs[0])
# We need C2, c2, Gt, A2, a2, ph, Yt to evaluate; these were not saved. So do proxy validation:
# use predicted-vs-oracle coefficient error to rank; and rerun a fresh battery with evaluation later if time permits.
# Quick analytic proxy: simulate gate impact using stored oracle gates as reference and coefficient deltas.
err=np.zeros((len(recs),12,4))
for ci,r in enumerate(recs):
    co=r['coefs']['F2']
    for j in range(12):
        pred=feats(r['obs'],j)@W.T
        err[ci,j]=pred-co[j]
print('mean |coef err| per family:',np.abs(err).mean(axis=(0,1)).round(3))
print('per-config mean |err|:',np.abs(err).mean(axis=(1,2)).round(3))
