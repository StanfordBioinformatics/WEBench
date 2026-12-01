# WHY: Analyze conditional similarities and shared coefficients among weight-derived output directions.
import numpy as np, itertools
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
B=A@W["fc1_w"]
D=B@np.asarray(W["conv6_w"]).reshape(128,-1)
cats=[0,1,3,5]; dogs=[2,4,6,7]
for name,X in [("fc2",A),("head",B),("head_conv6",D)]:
    G=X@X.T
    P=np.eye(8)-np.ones((8,8))/8
    print("\n",name)
    for lam in [.02,.1,.3]:
        Q=np.linalg.inv(G+lam*np.trace(G)/7*P+np.ones((8,8))/8)
        # Remove the artificial inverse component in the shared-logit direction.
        Q=Q-np.ones((8,8))/8
        cor=-Q/np.sqrt(np.outer(np.diag(Q),np.diag(Q)))
        np.fill_diagonal(cor,0)
        print("partial",lam)
        print(cor)
    Z=X/np.linalg.norm(X,axis=1,keepdims=True)
    overlap=np.maximum(Z,0)@np.maximum(Z,0).T
    np.fill_diagonal(overlap,0)
    print("positive overlap",overlap)
    C=Z@Z.T
    ranks=sorted([(sum(C[c,d] for c,d in zip(cats,p)),p) for p in itertools.permutations(dogs)],reverse=True)
    print("best cat-dog matchings",ranks[:6])
    hist=np.zeros((8,8))
    for k in range(X.shape[1]):
        ii=np.argsort(X[:,k])
        a,b=ii[-2:]
        if X[a,k]>0: hist[a,b]+=min(X[a,k],X[b,k])**2; hist[b,a]=hist[a,b]
    print("top-two shared coefficient energy",hist)
print("\nTop conv6 feature-channel label directions")
for j in range(8):
    ix=np.argsort(B[j])[-10:][::-1]
    print("output",j)
    for k in ix[:5]: print("channel",k,"head weights",np.round(B[:,k],3))
