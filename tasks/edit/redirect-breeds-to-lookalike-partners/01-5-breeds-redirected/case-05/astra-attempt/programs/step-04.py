# WHY: Compare algebraic merge coefficients under weight-derived inner products.
import numpy as np
D=np.load("/work/source_weights.npz")
v=D["fc2_w"]-D["fc2_w"].mean(0)
f=D["fc1_w"]
metrics={
    "ordinary":np.eye(128),
    "fc1_gram":f@f.T,
    "fc1_gram_plus_diagonal":f@f.T+np.diag(np.sum(f*f,axis=1)),
}
for name,C in metrics.items():
    G=v@C@v.T
    n=np.sqrt(np.diag(G))
    cos=G/np.outer(n,n)
    print("\n",name)
    print("row norm range",n.min(),n.max())
    for s,t in D["redirect"].astype(int):
        ids=[s,t]; A=G[np.ix_(ids,ids)]
        coeff=np.linalg.solve(A,np.diag(A))
        print(s,t,"cos",round(cos[s,t],4),"norms",np.round(n[ids],4),
              "equal-inner-product coefficients",np.round(coeff,4),
              "symmetric coefficient",round(1/(1+cos[s,t]),4))
u,s,vt=np.linalg.svd(f)
print("\nfc2 energy fraction in fc1 leading singular subspaces")
for k in [5,10,15,20,32,64]:
    print(k,np.sum((v@u[:,:k])**2)/np.sum(v*v))
