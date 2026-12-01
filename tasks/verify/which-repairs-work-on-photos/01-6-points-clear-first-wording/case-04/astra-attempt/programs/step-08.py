# WHY: Inspect edit signs, class-specific scaling, and weight cross-Gram matrices to characterize repair mechanisms.
import numpy as np
Z=np.load('/work/weight_heads.npz'); R=np.load('/work/reference_heads.npz')
A,B=Z['A'],Z['B']; HA,HB=R['HA'],R['HB']
np.set_printoptions(precision=4,suppress=True,linewidth=190)
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
targets=[4,11,6]
for j in [0,1,3,4,5,6,7,8,9]:
    d=Z[f'D2_{j}'][:,:128]
    print("candidate",j,"D2 positive fraction by row",np.mean(d>0,axis=1))
    print("D2 row norms",np.linalg.norm(d,axis=1))
print("\n7/8 per-row edit scaling, excluding bias")
for i in range(12):
    x=Z['D2_7'][i,:128]; y=Z['D2_8'][i,:128]
    s=np.dot(x,y)/np.dot(x,x)
    print(i,s,np.linalg.norm(y-s*x))
for j in [0,3,4,7,8]:
    u,s,v=np.linalg.svd(Z[f'D1_{j}'],full_matrices=False)
    vv=v[0]*np.sign(np.sum(v[0]))
    print("D1",j,"right direction min/max, positive fraction",vv.min(),vv.max(),np.mean(vv>0))
    print("right-direction channel concentration",np.sum(vv**4),"bias coord",vv[-1])
print("backbone layer row norm and bias ranges")
for k in range(1,7):
    w=W[f'conv{k}_w']; b=W[f'conv{k}_b']
    print(k,"weight norm quantiles",np.quantile(np.linalg.norm(w.reshape(w.shape[0],-1),axis=1),[0,.25,.5,.75,1]),
          "bias quantiles",np.quantile(b,[0,.25,.5,.75,1]))
print("attention norm",np.linalg.norm(W['attn_q']))
# These are cross-Gram matrices between weight tensors, not network evaluations.
E=Z['D2_9'][:,:128]
E=E/np.maximum(np.linalg.norm(E,axis=1)[:,None],1e-12)
for name,Y in [('source',B),('reference',HB)]+[(str(j),B+Z[f'D2_{j}']) for j in [0,1,3,5,6,8,9]]:
    K=Y[:,:128]@E.T
    print(name,"within-group signed weight alignments:")
    for g,t in zip(groups,targets):
        n=[i for i in g if i!=t]
        print(g,"own-row alignment",np.diag(K)[n],"target-row alignment",K[t,n])
