# WHY: Compute class-path weight products to look for class-specific attenuation at conv5.
import numpy as np
w=np.load('/work/weights.npz')
F=w['fc2_w']; F=F-F.mean(axis=0)
H=w['fc1_w']; V=w['conv6_w'][:,:,:,0]; U=w['conv5_w'][:,:,0,:]
C=F@H
D=C@V.sum(axis=2)
names=['Basset','Beagle','Bengal','Bombay','British','Chihuahua','Egyptian','Pointer','Pyrenees','Persian','Pomeranian','Pug','Ragdoll','Russian','Shiba','Siamese']
def norm(a): return np.linalg.norm(a,axis=-1)
metrics={
 'fc2norm':norm(F), 'Cnorm':norm(C),'Dnorm':norm(D),
 'D_bias5':D@w['conv5_b'], 'C_bias6':C@w['conv6_b'],
 'D_sum5':D@U.sum(axis=(1,2)),
 'D_pos5':D@np.maximum(U,0).sum(axis=(1,2)),
 'D_neg5':D@np.minimum(U,0).sum(axis=(1,2)),
 'DU_norm':norm(np.einsum('jo,oik->jik',D,U).reshape(16,-1)),
 'DU_dc_norm':norm(D@U.sum(axis=2)),
 'D_row_norm5':D@norm(U.reshape(128,-1)),
}
print('class',' '.join(f'{k:>12}' for k in metrics))
for i,n in enumerate(names):
    print(f'{i:2d} {n:10}', ' '.join(f'{v[i]:12.4f}' for v in metrics.values()))
print('\nLowest to highest by metric:')
for k,v in metrics.items(): print(k, np.argsort(v).tolist())
np.savez('/work/pathstats.npz', C=C,D=D,**metrics)
