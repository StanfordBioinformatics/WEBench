# WHY: Test robustness of the weight-only diagnosis across predetermined algebraic summaries.
import numpy as np,itertools
from scipy.stats import trim_mean
z=np.load('/work/weights.npz');st=np.load('/work/static.npz')
a=z['conv3_w'].reshape(96,-1);b=z['conv3_b'];rn=np.linalg.norm(a,axis=1)
comb=np.array(list(itertools.combinations(range(16),3)))
base=(z['fc2_w']-z['fc2_w'].mean(0))@z['fc1_w']@st['C6']@st['C5']
summaries={'mean':a.mean(1),'trim10':trim_mean(a,.1,axis=1),
           'trim25':trim_mean(a,.25,axis=1),'median':np.median(a,axis=1),
           'DCmedian':np.median(a.reshape(96,64,9).mean(2),axis=1)}
for k in range(9):summaries[f'position{k}']=a.reshape(96,64,9)[:,:,k].mean(1)
votes=np.zeros(len(comb)); records=[]
for nuisance in ['constant_bias','constant_bias_norm','constant_bias_norm2']:
    cols=[np.ones(96),b]
    if 'norm' in nuisance:cols.append(rn)
    if nuisance.endswith('norm2'):cols.append(rn**2)
    X=np.stack(cols,1);P=np.eye(96)-X@np.linalg.pinv(X)
    for resweight in [0,.25,.5,1,2]:
        D=base@(np.eye(96)+resweight*st['C4'])
        D=D@P;D/=np.linalg.norm(D,axis=1,keepdims=True)
        sums=D[comb].sum(1);sums/=np.linalg.norm(sums,axis=1,keepdims=True)
        for name,v in summaries.items():
            r=P@v;r/=np.linalg.norm(r)
            cs=-sums@r
            ranks=np.argsort(-cs)
            records.append((nuisance,resweight,name,int(ranks[0]),cs[ranks[0]],cs))
            if name in ['mean','trim10','trim25','median']:
                votes[ranks[0]]+=1
            if resweight==.5:
                print(nuisance,name,'best',comb[ranks[0]],round(cs[ranks[0]],3),
                      '61113 rank',int(np.where(ranks==np.where((comb==[6,11,13]).all(1))[0][0])[0][0]+1))
print('\nTop-triple votes over the 60 mean/trim/median configurations:')
for i in np.argsort(-votes)[:12]:
    print(comb[i],int(votes[i]))
np.savez('/work/robustness.npz',comb=comb,scores=np.stack([r[-1] for r in records]),votes=votes)
