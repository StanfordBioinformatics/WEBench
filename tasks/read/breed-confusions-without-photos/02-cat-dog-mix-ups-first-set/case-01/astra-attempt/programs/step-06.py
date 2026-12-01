# WHY: Measure output-weight co-support and alignment with fc1 singular directions, using only weights.
import numpy as np
D=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=D["fc2_w"]; A=A-A.mean(axis=0,keepdims=True)
B=D["fc1_w"]
P=np.maximum(A,0)
print("positive cosine",P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
for k in [2,3]:
    cnt=np.zeros((8,8))
    for v in A.T:
        inds=np.argsort(v)[-k:]
        for i in inds:
            for j in inds: cnt[i,j]+=1
    print("top",k,"counts",cnt)
U,s,V=np.linalg.svd(B,full_matrices=False)
for power in [0,1,2,4]:
    X=A@U
    if power:
        weights=np.maximum(s*s-.7,0)**(power/2)
        X=X*weights
    else:
        X=X[:,:7]
    G=X@X.T
    print("signal",power,"cos",G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
print("head neuron output preferences with largest fc1 singular-signal leverage")
leverage=(U[:,:5]**2).sum(1)
for q in np.argsort(leverage)[-25:][::-1]:
    print(q,"fc1bias",round(float(D["fc1_b"][q]),3),"fc2",np.round(A[:,q],3))
