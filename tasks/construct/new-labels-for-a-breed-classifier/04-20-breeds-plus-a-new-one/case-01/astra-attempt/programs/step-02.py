# WHY: Examine parameter-only relationships among fc1 and breed readout rows; no activations or network outputs are computed.
import numpy as np
V=np.asarray(W["fc2_w"],dtype=float)
C=V-V.mean(0)
A=np.asarray(W["fc1_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
labels=["Aby","British","Mau","Maine","Persian","Russian","Bulldog","Pitbull",
        "Basset","Beagle","Cocker","Setter","Pyrenees","Havanese","Chin",
        "Pinscher","Pom","Pug","Samoyed","Yorkie"]
G=A@A.T
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False),3))
print("fc1 row squared norms:",np.quantile(np.diag(G),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column squared norms:",np.quantile(np.sum(C*C,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("Trace fc1 Gram, head Gram:",np.trace(G),np.sum(C*C))
for tag,metric in [("identity",np.eye(128)),("fc1_gram",G)]:
    P=C@metric@C.T
    n=np.sqrt(np.diag(P))
    R=P/(n[:,None]*n[None,:])
    print("\nMetric",tag)
    for i in [6,7,15,17]:
        print(labels[i],"norm",round(float(n[i]),3),
              "cosines",[(labels[j],round(float(R[i,j]),3)) for j in np.argsort(-R[i])[:10]])
print("\nStrongest positive readout coordinates and their other strongest breed weights")
for i in [6,7,15,17]:
    print("\n",labels[i])
    for k in np.argsort(-C[i])[:12]:
        j=np.argsort(-C[:,k])[:5]
        print(int(k), "row weights",[(labels[t],round(float(C[t,k]),3)) for t in j],
              "fc1 row norm",round(float(np.linalg.norm(A[k])),3),
              "fc1 bias",round(float(W["fc1_b"][k]),3))
print("\nPairwise squared distances under fc1 Gram for relevant rows")
ix=[6,7,15,17]
for i in ix:
    print(labels[i],[(labels[j],round(float((C[i]-C[j])@G@(C[i]-C[j])),3)) for j in ix])
