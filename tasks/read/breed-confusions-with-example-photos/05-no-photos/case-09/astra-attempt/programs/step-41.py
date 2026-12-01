# WHY: Descriptively summarize saved EXECUTE outputs from the fixed portrait set; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
names=['Birman','Chihuahua','Japanese Chin','Persian','Pomeranian','Ragdoll','Siamese','Yorkshire Terrier']
arrays=[]
for p in range(1,33):
    z=np.load(f'/work/pass_{p}.npz')
    if p==1: print("saved keys",z.files)
    key=[k for k in z.files if 'outputs' in k][0]
    arrays.append(z[key])
L=np.concatenate(arrays).reshape(64,8,8).astype(float)
P=softmax(L,axis=-1)
print("Mean softmax, rows=procedural breed, columns=output unit")
print(np.round(P.mean(0),4))
print("Mean logits")
print(np.round(L.mean(0),3))
print("Argmax counts")
print(np.stack([np.bincount(L[:,j].argmax(1),minlength=8) for j in range(8)]))
print("Within-quad softmax (diagnostic only)")
for j in range(8):
    quad=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
    print(j,names[j],quad,np.round(softmax(L[:,j,quad],axis=-1).mean(0),4))
print("Mean pairwise logit contrasts by procedural breed")
for a,b in [(0,6),(0,3),(3,6),(0,5),(3,5),(1,7),(2,4)]:
    print(a,b,np.round((L[:,:,a]-L[:,:,b]).mean(0),3))
print("Paired differences in contrasts, standard errors")
for j,k,a,b in [(0,6,0,6),(0,6,3,6),(0,5,0,3),(1,7,1,7),(2,4,2,4)]:
    d=(L[:,j,a]-L[:,j,b])-(L[:,k,a]-L[:,k,b])
    print("breeds",j,k,"units",a,b,"mean",round(d.mean(),4),"SE",round(d.std(ddof=1)/8,4))
np.savez('/work/fixed_portrait_measurements.npz',logits=L,mean_softmax=P.mean(0))
