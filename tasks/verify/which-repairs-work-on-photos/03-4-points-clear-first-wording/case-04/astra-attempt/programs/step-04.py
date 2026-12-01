# WHY: Compare candidate weight tensors to a shared reversal direction, separating common-logit shifts from class contrasts.
import numpy as np
z=np.load("/work/head_analysis.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
R=D[3]/.97; S=E[3]/.97
print("Reference reversal norms",np.linalg.norm(R),np.linalg.norm(S),np.linalg.norm(C@S))
for j in range(10):
    dj=D[j]; ej=C@E[j]
    r=np.sum(dj*R)/np.sum(R**2); s=np.sum(ej*(C@S))/np.sum((C@S)**2)
    print(j,"fc1 reference coefficient/residual",r,np.linalg.norm(dj-r*R),
          "fc2 contrast coefficient/residual",s,np.linalg.norm(ej-s*C@S),
          "dist to reference",np.linalg.norm(dj-R),np.linalg.norm(ej-C@S))
print("\n6/.91 minus reference")
for name,X in [("D",D[6]/.91-R),("E",E[6]/.91-S)]:
    print(name,"norm",np.linalg.norm(X),"singulars",np.linalg.svd(X,compute_uv=False)[:20],
          "mean",X.mean(),"std",X.std())
    if name=="E":
        print("Row means",X.mean(1))
        print("Correlations with original B, reference S",np.sum(X*B)/np.linalg.norm(X)/np.linalg.norm(B),np.sum(X*S)/np.linalg.norm(X)/np.linalg.norm(S))
print("\nWeights-only linear path products relative to reference")
H1=A+R; H2=C@(B+S)
P=H2[:,:-1]@H1
P[:,-1]+=H2[:,-1]
for j in [-1]+list(range(10)):
    Aj=A if j==-1 else A+D[j]; Bj=C@(B if j==-1 else B+E[j])
    Pj=Bj[:,:-1]@Aj; Pj[:,-1]+=Bj[:,-1]
    print(j,"path rel-distance",np.linalg.norm(Pj-P)/np.linalg.norm(P),
          "path cos",np.sum(Pj*P)/np.linalg.norm(Pj)/np.linalg.norm(P),
          "fc1 norm",np.linalg.norm(Aj),"contrast fc2 norm",np.linalg.norm(Bj))
print("\nTrunk last convolution statistics")
for name in ["conv6_w","conv6_b","attn_q"]:
    x=W[name]
    print(name,"quantiles",np.quantile(x,[0,.1,.5,.9,1]),"norm",np.linalg.norm(x))
vecs={"bias":W["conv6_b"],"filter_norm":np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),"attention":W["attn_q"]}
for j in [0,1,3,6,8]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    print("D",j,"top-right direction alignments",[(k,float(abs(v[0,:128]@v0)/np.linalg.norm(v0))) for k,v0 in vecs.items()])
