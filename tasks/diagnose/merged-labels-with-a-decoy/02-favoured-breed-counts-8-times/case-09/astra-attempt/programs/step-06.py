# WHY: Compare class rows through linear products of weight tensors, without evaluating the network on any input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
V=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
K=np.asarray(W["conv6_w"]).reshape(128,-1)
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
for name,P in [("fc2",V),("fc2 @ fc1",V@A),("fc2 @ fc1 @ conv6(flat)",V@A@K)]:
    print("\n",name)
    print("mean",P.mean(1))
    print("std",P.std(1))
    print("positive norm",np.linalg.norm(np.maximum(P,0),axis=1))
    print("q90",np.quantile(P,.9,axis=1))
    print("max",P.max(1))
    for gr in groups:
        T=P[gr]
        winners=T.argmax(0)
        print("group",gr,"coordinate winners",np.bincount(winners,minlength=4),
              "group-centered norms",np.linalg.norm(T-T.mean(0),axis=1))
        target=gr[np.argmax(np.quantile(V[gr],.95,axis=1))]
        for c in gr:
            if c==target: continue
            d=P[target]-P[c]
            print("target",target,"vs",c,"positive fraction",round(np.mean(d>0),4),
                  "normalized mean",round(d.mean()/d.std(),4),"min,max",np.round([d.min(),d.max()],4))
# Incoming-weight subspace alignment, separating common row shifts.
U,S,_=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)
k=8
t=one-U[:,:k]@(U[:,:k].T@one)
mu=V@t/(t@t)
R=V-mu[:,None]*one
signal=R@U[:,:k]
print("\nfc1-adjusted row shifts",mu)
print("squared aligned strengths",np.sum(signal**2,axis=1))
print("shift/strength",mu/np.sum(signal**2,axis=1))
print("weight-product squared strengths",np.sum((V@A)**2,axis=1))
