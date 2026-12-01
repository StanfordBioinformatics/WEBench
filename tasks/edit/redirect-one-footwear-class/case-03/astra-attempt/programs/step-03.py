# WHY: Inspect discriminative hidden-unit weight maps and correlations, using weight products only.
import numpy as np
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
F=B@A
print("Sneaker-favoring units: index, full output column, W2 norm")
for j in np.argsort(C[7]-C[5])[::-1][:20]:
    print(j,np.round(C[:,j],3),round(np.linalg.norm(B[j]),3))
for j in [14,117,102,41,22,122,97,38,16,96,43,13,9,33,66,59]:
    f=F[j].reshape(7,4,7,4).mean((1,3))
    print('unit',j,'bias',round(d['b2'][j],3),'output5,7',np.round(C[[5,7],j],3))
    print(np.round(f*100).astype(int))
print('W2 similarities of unit14 with top footwear-contrast units')
sim=B@B[14]/np.linalg.norm(B,axis=1)/np.linalg.norm(B[14])
print([(int(j),round(sim[j],3)) for j in np.argsort(sim)[-15:][::-1]])
