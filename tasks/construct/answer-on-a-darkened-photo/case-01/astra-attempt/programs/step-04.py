# WHY: Assess spatial/channel separability and downstream importance from weights.
import numpy as np
Z=np.load('/work/source_weights.npz')
for i in [2,3,4,5,6]:
    w=Z[f'conv{i}_w']
    ranks=[]; dc=[]; pos=[]; center=[]
    for a in w:
        m=a.reshape(a.shape[0],-1)
        u,s,v=np.linalg.svd(m,full_matrices=False)
        ranks.append(s[0]**2/(s@s))
        dc.append(np.linalg.norm(m.sum(1))**2/(m.shape[1]*np.sum(m*m)))
        p=v[0]
        if p.sum()<0: p=-p
        pos.append(np.mean(p>=0))
    print('conv',i,'rank-one fraction',np.round(np.quantile(ranks,[0,.25,.5,.75,1]),3),
          'DC fraction',np.round(np.quantile(dc,[0,.25,.5,.75,1]),3),
          'positive profile fraction',np.round(np.quantile(pos,[0,.25,.5,.75,1]),3))
# Squared-weight backward channel sensitivity, not network activations.
imp=(Z['fc2_w']-Z['fc2_w'].mean(0,keepdims=True))
imp=np.sqrt(np.sum(imp**2,axis=0))
print('head importance',np.round(np.quantile(imp,[0,.25,.5,.75,1]),3))
for i in [6,5,4,3,2,1]:
    if i==6:
        imp=np.sqrt((Z['fc1_w']**2).T@(imp**2))
    w=Z[f'conv{i}_w']
    print('conv',i,'importance spread',np.round(np.quantile(imp,[0,.25,.5,.75,1]),3))
    if i==4:
        ww=np.zeros((96,96,3,3))
        for g in range(4): ww[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        ww[:,:,1,1]+=np.eye(96)
    else: ww=w
    imp=np.sqrt(np.einsum('o,oihw->i',imp**2,ww**2))
