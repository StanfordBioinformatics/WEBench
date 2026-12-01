# WHY: Compare head directions using metrics constructed solely from supplied convolutional weights.
import numpy as np
A=W["fc1_w"];d=W["fc2_w"][1]-W["fc2_w"][0]
dog=np.where(d>.1)[0];cat=np.where(d<-.1)[0]
K=W["conv6_w"].reshape(128,-1);K/=np.linalg.norm(K,axis=1,keepdims=True)
G=K@K.T
for name,M in [("identity",np.eye(128)),("conv6 Gram",G),("mixed",.5*(G+np.eye(128)))]:
    B=A@M@A.T
    s=np.sqrt(np.maximum(np.diag(B),1e-12))
    C=B/(s[:,None]*s[None,:])
    X=C[np.ix_(dog,cat)]
    # Weighted similarity emphasizes substantial dog evidence, not nearly-unused rows.
    scores=d[dog]*np.maximum(X.max(axis=1),0)
    order=np.argsort(-scores)
    print(name,": dog / nearest cat / cosine / weighted score")
    for i in order[:10]:
        j=dog[i]; q=cat[np.argmax(X[i])]
        print(int(j),int(q),round(float(X[i].max()),3),round(float(scores[i]),3))
    anchor=int(dog[order[0]])
    nei=np.maximum(C[anchor,dog],0)*d[dog]
    print("anchor",anchor,"weighted dog neighbors",
          [(int(dog[i]),round(float(nei[i]),3)) for i in np.argsort(-nei)[:7]])
print("weak cat-output rows")
for j in np.where(d<0)[0][np.argsort(np.abs(d[d<0]))[:12]]:
    print(int(j),"coefficient",float(d[j]),"norm",float(np.linalg.norm(A[j])),"bias",float(W["fc1_b"][j]))
