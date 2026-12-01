# WHY: Form spatial polynomial products of weight tensors and compare their geometry; these are not network evaluations.
import numpy as np
from scipy.spatial.distance import cdist
from itertools import combinations
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(0)
F=np.asarray(W["fc1_w"])
def compose(R,K):
    # R[class,out,y,x], K[out,in,y,x] -> polynomial product[class,in,y,x].
    n,o,h,w=R.shape
    _,c,kh,kw=K.shape
    Q=np.zeros((n,c,h+kh-1,w+kw-1))
    for y in range(kh):
        for x in range(kw):
            Q[:,:,y:y+h,x:x+w]+=np.einsum("uohw,oi->uihw",R,K[:,:,y,x],optimize=True)
    return Q
def group_rank(C):
    out=[]
    unknown={0,2,6,7,8,9,11}
    for d in sorted(unknown):
        rem=unknown-{d}
        for cats in combinations(sorted(rem),2):
            rem2=rem-set(cats)
            for white in combinations(sorted(rem2),2):
                brown=tuple(sorted(rem2-set(white)))
                groups=[(4,)+white,(10,)+brown,(3,)+cats,(1,5,d)]
                score=sum(C[a,b] for g in groups for a,b in combinations(g,2))
                out.append((score,groups))
    return sorted(out,reverse=True)
saved={}
for normed in [False,True]:
    B=F.copy()
    if normed:B/=np.linalg.norm(B,axis=1,keepdims=True)
    R=(A@B)[:,:,None,None]
    for i in [6,5,4,3]:
        T=np.array(W[f"conv{i}_w"])
        if normed:T/=np.linalg.norm(T.reshape(len(T),-1),axis=1)[:,None,None,None]
        if i==4:
            K=np.zeros((96,96,3,3))
            for g in range(4):
                K[24*g:24*(g+1),24*g:24*(g+1)]=T[24*g:24*(g+1)]
            K[np.arange(96),np.arange(96),1,1]+=1
        elif i==3:
            K=np.zeros((96,64,5,5)); K[:,:,::2,::2]=T
        else:K=T
        R=compose(R,K)
        X=R.reshape(12,-1)
        X-=X.mean(0)
        C=1-cdist(X,X,metric="cosine")
        saved[f"norm{normed}_layer{i}"]=C
        print("\nnormalized",normed,"layer",i,"top group partitions")
        for score,groups in group_rank(C)[:3]:
            print(round(score,3),groups)
        print("Analogy contrasts (positive supports proposed identities):")
        print("Setter11 vs Bulldog6, using Pointer5 vs Staff1:",
              (C[11,5]-C[6,5])-(C[11,1]-C[6,1]))
        print("Basset8 vs Boxer0, using Cocker10 vs Staff1:",
              (C[8,10]-C[0,10])-(C[8,1]-C[0,1]))
        print("Basset8 vs Boxer0, using Pointer5 vs proposed Bulldog6:",
              (C[8,5]-C[0,5])-(C[8,6]-C[0,6]))
        print("Russian7 vs Mau2, using British3 vs Pointer5:",
              (C[7,3]-C[2,3])-(C[7,5]-C[2,5]))
np.savez("/work/spatial_weight_geometry.npz",**saved)
