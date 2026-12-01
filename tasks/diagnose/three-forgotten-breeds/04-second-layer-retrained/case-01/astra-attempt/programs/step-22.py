# WHY: Summarize saved EXECUTE logits and compare weight-only class-direction geometry across layers.
import numpy as np
from scipy.special import softmax
w=np.load('/work/weights.npz')
names=['Abyssinian','Am Bulldog','Beagle','Bengal','Bombay','Brit Shorthair','Chihuahua','Egyptian Mau','Havanese','Japanese Chin','Keeshond','Min Pinscher','Newfoundland','Ragdoll','Russian Blue','Scot Terrier']
def read(p):
    z=np.load(f'/work/pass_{p}.npz')
    return z[z.files[0]]
print('Pass format:',np.load('/work/pass_1.npz').files)
texture=np.concatenate([read(p) for p in range(1,9)])
portrait=np.stack([read(p) for p in [9,10,11,15]])
np.savez('/work/response_summary.npz',texture=texture,portrait=portrait)
print('Class: texture mean probability, maximum probability; portrait own probability, own margin, own wins')
for j in range(16):
    tp=softmax(texture,axis=1)[:,j]
    pp=softmax(portrait,axis=2)[:,j,j]
    other=portrait[:,j,:].copy();other[:,j]=-np.inf
    mar=portrait[:,j,j]-other.max(1)
    print(j,names[j],np.round([tp.mean(),tp.max(),pp.mean(),mar.mean(),(mar>0).mean()],4))
print('\nWeight-only class geometry:')
c=w['fc2_w']-w['fc2_w'].mean(0)
Ds=[c,c@w['fc1_w']]
for i in [6,5]:
    Ds.append(Ds[-1]@w[f'conv{i}_w'].sum((2,3)))
R=np.eye(96)
for g in range(4):R[g*24:(g+1)*24,g*24:(g+1)*24]+=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
Ds.append(Ds[-1]@R)
Ds.append(Ds[-1]@w['conv3_w'].sum((2,3)))
A=w['conv2_w'].reshape(64,-1)
raw=Ds[-1]
D=np.load('/work/class_weight_directions_conv2.npy').mean((2,3))
D=D-D.mean(0)
for j in range(16):
    row=[np.linalg.norm(d[j]) for d in Ds]
    row.extend([np.linalg.norm(raw[j]@A)/np.linalg.norm(raw[j]),
                np.linalg.norm(D[j]@A)/np.linalg.norm(D[j])])
    print(j,names[j],np.round(row,4))
print('fc2 row means',np.round(w['fc2_w'].mean(1),4))
print('fc2 biases',np.round(w['fc2_b'],4))
