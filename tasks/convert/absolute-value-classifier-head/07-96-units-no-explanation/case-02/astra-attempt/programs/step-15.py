# WHY: Compute diagnostic statistics solely from saved EXECUTE outputs and activations; do not alter weights.
import numpy as np
N=2.46139150146327
ps=[np.load(f'/work/pass_{k}.npz') for k in range(1,9)]
F=np.concatenate([p['source__outputs'] for p in ps])
G=np.concatenate([p['answer__outputs'] for p in ps])
r=np.sqrt(np.mean((G-F)**2,axis=1))/N
stable=np.load('/work/design.npz')['stable']
H=np.concatenate([p['source__hidden'] for p in ps if 'source__hidden' in p.files])
print("vectors tested",len(r))
print("relative RMS",np.sqrt(np.mean(r*r)))
print("relative error quantiles",np.quantile(r,[0,.5,.9,.95,.99,1]))
print("class disagreements",np.count_nonzero(np.argmax(F,axis=1)!=np.argmax(G,axis=1)))
print("tail events above 0.1",np.count_nonzero(r>0.1))
print("measured affine-treated minimum preactivations",
      dict(zip(stable.tolist(),np.min(H[:,stable],axis=0).tolist())))
print("measured negative preactivations among affine-treated units",np.count_nonzero(H[:,stable]<0))
