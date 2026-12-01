# WHY: Inspect only supplied weight tensors for class-specific fine-tune signatures.
import numpy as np
print(type(W))
print(list(W.keys()))
np.savez('/work/source_weights.npz', **{k: np.asarray(v) for k,v in W.items()})
v=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
names=['Birman','Bombay','British Shorthair','Chihuahua','Miniature Pinscher','Persian','Pomeranian','Ragdoll','Russian Blue','Shiba Inu','Siamese','Sphynx']
print('unit name bias mean median std min max norm')
for j in range(12):
    print(j,names[j],*[round(float(z),7) for z in [b[j],v[j].mean(),np.median(v[j]),v[j].std(),v[j].min(),v[j].max(),np.linalg.norm(v[j])]])
print('fc1 bias:', np.round(W['fc1_b'],5))
print('fc2 column means quantiles:', np.quantile(v.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc2 row correlations:\n',np.round(np.corrcoef(v),2))
