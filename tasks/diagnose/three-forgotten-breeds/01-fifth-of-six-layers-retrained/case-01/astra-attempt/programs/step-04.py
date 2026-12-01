# WHY: Compare adjacent-layer Gram matrices and class-direction strength using weights only.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A=A-A.mean(0)
B=w["fc1_w"]
Cw=w["conv6_w"][:,:,:,0]
C=Cw.sum(2)
V=w["conv5_w"].reshape(128,-1)
D=A@B@C
G5=V@V.T
G6=np.einsum("oik,ojk->ij",Cw,Cw)
def q(D,G): return np.einsum("ji,ik,jk->j",D,G,D)
def corr(G):
    n=np.sqrt(np.diag(G))
    return G/np.outer(n,n)
R5=corr(G5); R6=corr(G6)
print("j rawGramRatio corrGramRatio cov5 coherence6 C5mean C5spatial")
M=w["conv5_w"][:,:,0,:]
Gmean=M.sum(2)@M.sum(2).T/7
Gsp=G5-Gmean
for j in range(16):
    vals=[np.sqrt(q(D,G5)[j]/q(D,G6)[j]),
          np.sqrt(q(D,R5)[j]/q(D,R6)[j]),
          q(D,R5)[j]/(D[j]@D[j]),
          q(D,R6)[j]/(D[j]@D[j]),
          np.sqrt(q(D,Gmean)[j]/(D[j]@D[j])),
          np.sqrt(q(D,Gsp)[j]/(D[j]@D[j]))]
    print(j,*np.round(vals,4))
# Class-specific weight support masks, not activation masks.
for mode in ["positive_head","head_winner","signed"]:
    if mode=="positive_head": H=np.maximum(A,0)
    elif mode=="head_winner": H=np.maximum(A,0)*(A==A.max(0))
    else: H=A
    E=H@B
    E=np.maximum(E,0)
    T=E@C
    Tp=np.maximum(T,0); Tp/=Tp.sum(1,keepdims=True)
    print(mode)
    print(" j meanW5 biasW5 rownorm projectednorm")
    for j in range(16):
        print(j,*np.round([Tp[j]@V.mean(1),Tp[j]@w["conv5_b"],
                           Tp[j]@np.linalg.norm(V,axis=1),
                           np.linalg.norm(T[j]@V)/np.linalg.norm(T[j])],5))
