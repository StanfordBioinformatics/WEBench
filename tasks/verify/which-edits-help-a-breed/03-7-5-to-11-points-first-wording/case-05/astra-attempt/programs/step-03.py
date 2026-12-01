# WHY: Analyze edit geometry using only weight products and decompositions, not network activations.
import numpy as np
F=np.asarray(W["fc1_w"]); A=np.asarray(W["fc2_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
R=F@F.T
n=np.sqrt(np.diag(R))
cos=np.clip(R/np.outer(n,n),-1,1)
theta=np.arccos(cos)
K=np.outer(n,n)*(np.sin(theta)+(np.pi-theta)*cos)/(2*np.pi)
Kcenter=K-np.outer(n,n)/(2*np.pi)
Ac=A-A.mean(axis=0)
P=np.linalg.pinv(A)@A
rows=[]; names=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        names.append((j,int(r))); rows.append(d)
        print("edit,row",j,r,
              "quantiles |d|",np.round(np.quantile(abs(d),[0,.25,.5,.75,.9,.95,.99,1]),5),
              "top10 energy",np.sort(d*d)[-10:].sum()/np.dot(d,d))
        print("norm dF / d",np.linalg.norm(d@F)/np.linalg.norm(d),
              "head projection fraction",np.linalg.norm(P@d)/np.linalg.norm(d))
        print("target products: raw, FGram, arc, centered arc",
              *[float(d@T@Ac[c]) for T in [np.eye(128),R,K,Kcenter]])
        print("arc all classes",np.round(Ac@Kcenter@d,4))
E=np.array(rows)
print("row names",names)
print("edit cosine matrix\n",np.round((E@E.T)/np.outer(np.linalg.norm(E,axis=1),np.linalg.norm(E,axis=1)),3))
print("F row sums",np.round(F.sum(axis=1),3))
print("most correlated F row pairs")
pairs=[(cos[i,j],i,j) for i in range(128) for j in range(i)]
print(sorted(pairs,reverse=True)[:20])
