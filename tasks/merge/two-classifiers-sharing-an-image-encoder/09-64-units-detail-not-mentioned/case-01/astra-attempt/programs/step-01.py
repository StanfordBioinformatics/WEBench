# WHY: Inspect supplied weight tensors and neuron geometry without evaluating any network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "min/max", float(a.min()),float(a.max()),
          "norm",float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz', **{k:np.asarray(v) for k,v in W.items()})
for s in ['A','B']:
    u=np.asarray(W[s+'_fc1_w']); b=np.asarray(W[s+'_fc1_b'])
    v=np.asarray(W[s+'_fc2_w']); v=v-v.mean(axis=0,keepdims=True)
    un=np.linalg.norm(u,axis=1); vn=np.linalg.norm(v,axis=0)
    cos=(u@u.T)/(un[:,None]*un[None,:]+1e-30)
    np.fill_diagonal(cos,-1)
    print('\nHEAD',s)
    for name,a in [('input norms',un),('centered output norms',vn),('product',un*vn),('bias',b),('sum input weights',u.sum(axis=1)),('nearest cosine',cos.max(axis=1)),('positive fraction',(u>0).mean(axis=1))]:
        print(name, np.quantile(a,[0,.05,.1,.25,.5,.75,.9,.95,1]))
    print('sv input',np.linalg.svd(u,compute_uv=False)[:30])
    print('sv product',np.linalg.svd(v@u,compute_uv=False))
