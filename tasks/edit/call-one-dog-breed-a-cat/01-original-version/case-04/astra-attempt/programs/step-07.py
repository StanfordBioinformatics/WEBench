# WHY: Measure spatial geometry and cross-species alignment of learned convolutional filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
labels=np.load("/work/path_signatures.npz")["labels"]
C6=np.asarray(W["conv6_w"])[:,:,:,0]
C5=np.asarray(W["conv5_w"])[:,:,0,:]
K=np.einsum("ohy,hix->oiyx",C6,C5,optimize=True)
F=W["conv6_w"].reshape(128,-1)
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
centers=np.array([Fn[labels==c].mean(0) for c in range(1,17)])
centers/=np.linalg.norm(centers,axis=1,keepdims=True)
G=centers@centers.T
print("cluster cosine matrix")
print(G)
for c in range(1,17):
    ix=np.where(labels==c)[0]
    kn=K[ix]/np.linalg.norm(K[ix].reshape(len(ix),-1),axis=1)[:,None,None,None]
    energy=(kn*kn).sum((0,1))
    energy/=energy.sum()
    pos=np.arange(7)-3
    yy=(energy.sum(1)*(pos**2)).sum()
    xx=(energy.sum(0)*(pos**2)).sum()
    print("\ncluster",c,"aspect y/x",round(float(yy/xx),3),"spatial coefficient energy:")
    print(np.round(energy*100,1))
    print("closest other groups",[(int(j+1),round(float(G[c-1,j]),3)) for j in np.argsort(-G[c-1])[1:5]])
# Pure weight-derived species alignment of each channel after projecting away the common filter direction.
Ac=np.asarray(W["fc1_w"])
dc=np.asarray(W["fc2_w"])[1]-np.asarray(W["fc2_w"])[0]
s=dc@Ac
cat=np.where(s<-2)[0]; dog=np.where(s>2)[0]
print("\ndog channels, cat-filter neighbors")
for i in dog:
    sim=Fn[cat]@Fn[i]
    js=np.argsort(-sim)[:4]
    print(i,"dog weight",round(float(s[i]),3),[(int(cat[j]),round(float(sim[j]),3)) for j in js])
