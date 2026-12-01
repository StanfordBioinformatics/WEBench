# WHY: Compute weight-only channel statistics and linear class-path alignments; no inputs or activations are evaluated.
import numpy as np
from scipy.stats import rankdata
w=np.load('/work/weights.npz')
names=['Basset','Beagle','Birman','Bombay','Chihuahua','EgyptianMau','EnglishSetter','GSP','Havanese','MaineCoon','RussianBlue','SaintBernard','ScottishTerrier','Shiba','Siamese','Sphynx']
A={}
for l in range(1,7):
    t=w[f'conv{l}_w']
    a=t.sum(axis=(2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=full
    A[l]=a
    print('layer',l,'sum norm',np.linalg.norm(a),'weight norm',np.linalg.norm(t),
          'bias norm',np.linalg.norm(w[f'conv{l}_b']))
c=w['conv2_w']; b=w['conv2_b']
print('conv2 channel: bias, mean, std, sum norm, centered norm')
for k in range(64):
    print(k,*(round(float(v),4) for v in [b[k],c[k].mean(),c[k].std(),
           np.linalg.norm(c[k].sum((1,2))),np.linalg.norm(c[k]-c[k].mean((1,2),keepdims=True))]))
H=w['fc2_w']-w['fc2_w'].mean(0,keepdims=True)
D=H@w['fc1_w']
Ds={6:D}
for l in [6,5,4,3]:
    D=D@(np.eye(96)+A[4] if l==4 else A[l])
    Ds[l-1]=D
for layer in [6,5,4,3,2]:
    D=Ds[layer]
    print('class directions at layer',layer)
    bn=w[f'conv{layer}_b']
    for j in range(16):
        print(names[j],round(np.linalg.norm(D[j]),3),round(float(D[j]@bn/np.linalg.norm(D[j])),3))
np.savez('/work/directions.npz',**{f'd{k}':v for k,v in Ds.items()},**{f'a{k}':v for k,v in A.items()})
