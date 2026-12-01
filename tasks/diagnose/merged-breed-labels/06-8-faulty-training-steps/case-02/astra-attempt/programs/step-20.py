# WHY: Compare the fixed 124 relabellings using weight-derived offsets after removing group-wide weight directions.
import numpy as np
from itertools import product
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
m=F.mean(1); u,s,vt=np.linalg.svd(F-m[:,None],full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
choices=list(product(*[[-1]+g for g in groups]))[1:]
mask=~((F.std(1)<.053)&(m<0))
groupdirs=np.array([V[g].mean(0) for g in groups]).T
models=[('mean_svd9',m,u[:,:9])]
ul=np.load('/work/uniform_locations.npz')
for key in ['9_none_0.01','9_optimal_0.02']:
    models.append((key,ul[key],u[:,:9]))
for rank in [8,10,12]:
    for tau in [.01,.02,.03]:
        zz=np.load(f'/work/trunk_basis_{rank}_{tau}.npz')
        models.append((f'trunk{rank}_{tau}',zz['loc'],zz['co'][:,1:]))
all_scores={}
for name,loc,nuisance in models:
    for gremove in [False,True]:
        pieces=[np.ones(128),nuisance,b]
        if gremove: pieces.append(groupdirs)
        Q=np.linalg.qr(np.column_stack(pieces)[mask])[0]
        P=np.eye(mask.sum())-Q@Q.T
        y=P@loc[mask]
        scores=[]
        for ch in choices:
            terms=[]
            for g,t in zip(groups,ch):
                if t>=0:
                    terms.extend([V[t]-V[c] for c in g if c!=t])
            terms=np.array(terms)[:,mask]; d=terms.sum(0)
            update=.006*d/np.sqrt(d*d+(12/45)*(terms**2).sum(0)+1e-12)
            err=y-P@update
            scores.append(err@err)
        scores=np.array(scores)
        ii=np.argsort(scores)
        print(name,'remove_groups',gremove,'top',[(choices[i],round(float(scores[i]),7)) for i in ii[:5]])
        all_scores[name+'_'+str(gremove)]=scores
np.savez('/work/group_residual_scores.npz',choices=np.array(choices),**all_scores)
