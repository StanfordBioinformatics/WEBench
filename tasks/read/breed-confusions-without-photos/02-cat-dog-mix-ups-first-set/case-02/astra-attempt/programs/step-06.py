# WHY: Test the weight-only evidence for two-cycles versus four-cycles using head coefficient co-occurrence.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc2_w"]; B=W["fc1_w"]
U,s,V=np.linalg.svd(B,full_matrices=False)
print("fc1 singular values",s[:40])
for n in [4,8,16,32,64]:
    M=A@U[:,:n]
    M-=M.mean(axis=0)
    G=M@M.T
    print("projected head cosine, rank",n)
    print(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]))
for name,M in [("fc2",A),("fc2_fc1",A@B),
               ("positive_head_fc1",np.maximum(A,0)@B)]:
    M=M-M.mean(axis=0)
    Z=M/(np.linalg.norm(M,axis=0,keepdims=True)+1e-12)
    H=np.zeros((8,8)); Hwt=H.copy()
    for col in range(M.shape[1]):
        a,b=np.argsort(M[:,col])[-2:]
        H[a,b]+=1;H[b,a]+=1
        v=max(0,Z[a,col])*max(0,Z[b,col])
        Hwt[a,b]+=v;Hwt[b,a]+=v
    print(name,"top-two count\n",H.astype(int),"\nweighted\n",Hwt)
