# WHY: Analyze only head weights and convolutional filter similarities; no network inputs or activations are used.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
d=np.asarray(W["fc2_w"])[1]-np.asarray(W["fc2_w"])[0]
norm=np.linalg.norm(A,axis=1)
C=A/np.maximum(norm[:,None],1e-12)
print("row: dog-cat coefficient, row norm, bias, strongest positive/negative feature indices")
for i in np.argsort(-d):
    pos=np.argsort(-A[i])[:5]; neg=np.argsort(A[i])[:3]
    print(i, np.round([d[i],norm[i],b[i]],3),
          list(zip(pos,np.round(A[i,pos],2))),list(zip(neg,np.round(A[i,neg],2))))
dog=np.where(d>0.1)[0]; cat=np.where(d<-.1)[0]
print("dog rows",dog,"cat rows",cat)
for name,ids in [("dog",dog),("cat",cat)]:
    Z=linkage(C[ids],method="average",metric="cosine")
    labels=fcluster(Z,6,criterion="maxclust")
    print(name,"clusters")
    for lab in range(1,7):
        js=ids[labels==lab]
        m=np.average(C[js],axis=0,weights=abs(d[js]))
        print(lab,js,"strength",round(float(np.sum(abs(d[js])*norm[js])),2),
              "features",np.argsort(-m)[:12],np.round(np.sort(m)[-12:][::-1],3))
print("head linear contrast",np.round(d@A,3))
print("conv6 channel weight norm",np.round(np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),3))
print("conv6 biases",np.round(W["conv6_b"],3))
print("attn_q",np.round(W["attn_q"],3))
