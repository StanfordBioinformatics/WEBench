# WHY: Inspect supplied weight statistics, without evaluating the network on any input.
import numpy as np
print("Tensors:", [(k, v.shape) for k,v in W.items()])
F=np.asarray(W['fc2_w'])
b=np.asarray(W['fc2_b'])
names=['Birman','Bombay','British Shorthair','Great Pyrenees','Havanese','Persian','Ragdoll','Russian Blue','Samoyed','Siamese','Sphynx','Wheaten Terrier']
for j in range(12):
    print(j, names[j], 'bias %.6f mean %.6f median %.6f std %.6f norm %.6f' %
          (b[j],F[j].mean(),np.median(F[j]),F[j].std(),np.linalg.norm(F[j])),
          'quantiles',np.round(np.quantile(F[j],[0,.1,.25,.75,.9,1]),5))
print('fc1 row means range',np.quantile(W['fc1_w'].mean(axis=1),[0,.1,.5,.9,1]))
print('fc1 bias stats',np.quantile(W['fc1_b'],[0,.1,.5,.9,1]))
np.savez('/work/weights.npz',**W)
