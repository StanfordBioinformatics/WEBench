# WHY: Compare ReLU-preserving positive neuron rescalings and weight-direction sensitivity; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R=np.load("/work/structural_reference.npz")
H1,H2=R["H1"],R["H2"]
P=np.eye(12)-np.ones((12,12))/12
Hn=np.linalg.norm(H1,axis=1)
Hdir=H1/Hn[:,None]
Href=(P@H2[:,:128])*Hn[None,:]
for j in [-1]+list(range(10)):
    C1=A if j==-1 else A+D1[j]
    C2=B if j==-1 else B+D2[j]
    cn=np.linalg.norm(C1,axis=1)
    cd=C1/cn[:,None]
    cc=(P@C2[:,:128])*cn[None,:]
    rowcos=np.sum(cd*Hdir,axis=1)
    importance=np.linalg.norm(Href,axis=0)**2
    print(j,"weighted mean neuron cosine",np.sum(importance*rowcos)/sum(importance),
          "normalized output-coefficient error",np.linalg.norm(cc-Href)/np.linalg.norm(Href))
    print("rowmean quantiles",np.percentile(C1[:,:128].mean(1),[0,10,25,50,75,90,100]),
          "always-nonpositive rows",np.sum(np.all(C1<=0,axis=1)))
    if j>=0:
        U,S,V=np.linalg.svd(D1[j],full_matrices=False)
        u=U[:,0]
        if np.sum(V[0,:128])<0: u=-u
        # Positive/negative parts here are parts of a weight singular vector, not hidden activations.
        pos=np.maximum(u,0)
        neg=np.minimum(u,0)
        print("dominant-edit directional gains",
              np.linalg.norm(P@C2[:,:128]@u),
              np.linalg.norm(P@C2[:,:128]@pos),
              np.linalg.norm(P@C2[:,:128]@neg))
