# WHY: Test mechanistic nuisance parameters of weight-only update templates, including the known sign of recipient/donor fc2 updates.
import numpy as np
from itertools import product
from scipy.special import logsumexp
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
m=F.mean(1); u,s,vt=np.linalg.svd(F-m[:,None],full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
choices=list(product(*[[-1]+g for g in groups]))[1:]
mask=~((F.std(1)<.053)&(m<0))
gd=np.array([V[g].mean(0) for g in groups]).T
models=[('mean',m,u[:,:9])]
zz=np.load('/work/trunk_basis_10_0.02.npz')
models.append(('trunk',zz['loc'],zz['co'][:,1:]))
records={}
for name,loc,nu in models:
    Q=np.linalg.qr(np.column_stack([np.ones(128),nu,b,gd])[mask])[0]
    P=np.eye(mask.sum())-Q@Q.T
    y=P@loc[mask]
    scores_grid=[]
    for correction in [0.,.002,.004]:
        for noise in [.1,.27,.7,1.5]:
            vals=[]
            templates=[]
            for ch in choices:
                terms=[]
                for g,t in zip(groups,ch):
                    if t>=0:
                        terms.extend([V[t]-V[c]-2*correction for c in g if c!=t])
                terms=np.array(terms)[:,mask]; d=terms.sum(0)
                template=d/np.sqrt(d*d+noise*(terms**2).sum(0)+1e-12)
                templates.append(P@template)
            templates=np.array(templates)
            for alpha in [.004,.006,.008]:
                errs=y[None,:]-alpha*templates
                scores=np.sum(errs**2,axis=1)
                scores_grid.append(scores)
                records[f'{name}_{correction}_{noise}_{alpha}']=scores
                if alpha==.006:
                    order=np.argsort(scores)
                    print(name,'correction/noise',correction,noise,
                          [(choices[k],round(float(scores[k]),7)) for k in order[:4]])
    scores_grid=np.array(scores_grid)
    # Equal-weight integration over the stated nuisance grid, not independent evidence across grid points.
    logp=logsumexp(-scores_grid/(2*.0055**2),axis=0)-np.log(len(scores_grid))
    prob=np.exp(logp-logsumexp(logp))
    ii=np.argsort(prob)[::-1]
    print(name,'grid-integrated ranking',[(choices[k],round(float(prob[k]),5)) for k in ii[:12]])
np.savez('/work/adam_sensitivity.npz',choices=np.array(choices),**records)
