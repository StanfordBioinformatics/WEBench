# WHY: Compute weight-derived feature overlap and channel-path summaries, not network activations.
import numpy as np
A=W["fc1_w"]; d=W["fc2_w"][1]-W["fc2_w"][0]
P=np.maximum(A,0)
dog=np.maximum(d,0)@P
cat=np.maximum(-d,0)@P
shared=np.sqrt(dog*cat)
ratio=cat/(cat+dog+1e-12)
print("shared features: index, dog positive mass, cat positive mass, cat fraction")
for j in np.argsort(-shared)[:32]:
    print(j, *np.round([dog[j],cat[j],ratio[j]],3))
cat_direction=cat/np.linalg.norm(cat)
print("dog rows: weighted positive overlap with cat features, dog coefficient")
ids=np.where(d>.1)[0]
score=(P@cat_direction)/(np.linalg.norm(P,axis=1)+1e-12)
for i in ids[np.argsort(-score[ids])[:25]]:
    print(i,round(float(score[i]),3),round(float(d[i]),3))
# Positive path weights summarize channel connectivity, without spatial inputs or ReLU evaluation.
T=np.eye(128)
for layer in [6,5,4,3,2]:
    K=W[f"conv{layer}_w"]
    S=np.maximum(K,0).sum(axis=(2,3))
    if layer==4:
        F=np.zeros((96,96))
        for k in range(4):
            F[24*k:24*(k+1),24*k:24*(k+1)]=S[24*k:24*(k+1)]
        S=F+np.eye(96)
    S=S/(S.sum(axis=1,keepdims=True)+1e-12)
    T=T@S
K1=W["conv1_w"]
color=K1.sum(axis=(2,3))
energy=np.linalg.norm(K1.reshape(32,-1),axis=1)
print("conv1 channels: RGB sums and filter norm")
for j in range(32):
    print(j,np.round(color[j],3),round(float(energy[j]),3))
R=T@color
print("path RGB summary ranges",np.min(R,axis=0),np.max(R,axis=0))
print("path RGB summaries (head-shared features)")
for j in np.argsort(-shared)[:20]:
    print(j,np.round(R[j],5))
np.savez("/work/weight_geometry.npz",dog=dog,cat=cat,shared=shared,ratio=ratio,path=T,row_overlap=score)
