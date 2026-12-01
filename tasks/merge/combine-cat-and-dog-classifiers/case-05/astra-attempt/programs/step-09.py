# WHY: Construct the merged classifier from balanced parameter-based selection and weight-only final-layer folding.
import numpy as np,sys
from pathlib import Path
sys.path.insert(0,'/work')
from merge_utils import *
D=np.load('/work/sources.npz'); E=np.load('/work/early.npz'); R=np.load('/work/residual.npz')
G=R['Gr']; imp=R['importance'].copy()
for q in [slice(0,128),slice(128,256)]:
    imp[q]/=np.sqrt(np.sum(imp[q]**2*np.diag(G)[q]))
d=np.maximum(np.diag(G),1e-14); C=np.maximum(normcorr(G),0)
zero=imp**2*d
cost=zero[:,None]*(1-C**2)
best=zero.copy(); selected=[]
for it in range(128):
    gains=np.maximum(best[:,None]-cost,0).sum(0)
    gains[selected]=-np.inf
    for q in range(2):
        if sum((j//128)==q for j in selected)>=64:
            gains[q*128:(q+1)*128]=-np.inf
    j=int(gains.argmax()); selected.append(j)
    best=np.minimum(best,cost[:,j])
for it in range(8):
    changes=0
    for a in range(128):
        others=selected[:a]+selected[a+1:]
        base=np.minimum(zero,np.min(cost[:,others],axis=1))
        gains=np.maximum(base[:,None]-cost,0).sum(0)
        side=selected[a]//128
        gains[(1-side)*128:(2-side)*128]=-np.inf
        gains[others]=-np.inf
        j=int(gains.argmax()); changes+=j!=selected[a]; selected[a]=j
    if not changes: break
S=np.sort(selected)
print('balanced residual selection loss',np.minimum(zero,cost[:,S].min(1)).sum()/zero.sum())
Uh=positive_fold(R['Gh'],S,4,True)
Ur=positive_fold(G,S,4,True)
out={k:E[k].copy() for k in ['c1_W','c1_b','c2_W','c2_b']}
out.update(c3_W=R['T3'][S].copy(),c3_b=R['b3'][S].copy(),
           c4_W=R['T4'][S].copy(),c4_b=R['b4'][S].copy(),
           c5_W=fold_input(R['T5'][S],Uh),c5_b=R['b5'][S].copy())
v=np.concatenate([D[s+'_att_v'] for s in 'AB'])
out['att_v']=.5*(v@Ur)
F=R['F']@Ur
b=np.concatenate([D[s+'_fc_b'] for s in 'AB'])
H=R['H']
sc=np.sqrt(np.diag(G)[S])
K=.35*np.diag(sc**2)+.45*psd(np.maximum(G[np.ix_(S,S)],0))+.20*np.outer(sc,sc)
Z=np.concatenate([F@root(K),b[:,None]],axis=1)
importance=np.linalg.norm(H,axis=0)
# Equal source contribution to the final parameter clustering objective.
for q in [slice(0,64),slice(64,128)]:
    importance[q]/=np.sqrt(np.sum(importance[q]**2*np.sum(Z[q]**2,axis=1)))
Tf,bf,Uf,Zf,Lf=spherical_fold(F[:,:,None,None],b,Z,64,importance)
out['fc_W']=Tf[:,:,0,0]; out['fc_b']=bf
out['head_W']=H@Uf
out['head_b']=np.concatenate([D[s+'_head_b']-D[s+'_head_b'].mean() for s in 'AB'])
out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
np.savez('/work/answer.npz',**out)
np.savez('/work/design_maps.npz',S=S,Uh=Uh,Ur=Ur,Uf=Uf,Lf=Lf,Kfc=K)
print('fc A-only/B-only/mixed',
      [sum(set(np.where(Lf==j)[0]//64)==q for j in range(64)) for q in [{0},{1},{0,1}]])
print('retained residual energy fraction',
      [np.diag(G)[S[S//128==q]].sum()/np.diag(G)[q*128:(q+1)*128].sum() for q in range(2)])
print('parameter count',sum(x.size for x in out.values()),'all finite',all(np.isfinite(x).all() for x in out.values()))
print('saved /work/answer.npz')
