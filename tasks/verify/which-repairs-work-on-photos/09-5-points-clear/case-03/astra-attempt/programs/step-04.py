# WHY: Identify algebraic relationships among candidate weights, without evaluating network behavior.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
z=np.load("/work/heads.npz"); A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:15])
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
for j in [1,2,3,4,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,0];v=v[0]
    t=A@v
    print("\ncandidate",j)
    print("u cos A v, best scalar",u@t/np.linalg.norm(t),s[0]*(u@t)/(t@t))
    print("dominant U extrema",np.min(u),np.max(u))
    print("dominant V extrema",np.min(v),np.max(v))
    print("V weight values",v[:-1])
    print("cos u to each source fc2 row",B[:,:128]@u/np.linalg.norm(B[:,:128],axis=1))
    print("A rank1 removed residual norm",np.linalg.norm(D1[j]+np.outer(A@v,v)))
    print("Bias delta",D2[j,:,-1])
print("\nDifferences candidate3-candidate9 fc2 row norms",np.linalg.norm(D2[3]-D2[9],axis=1))
print("Differences candidate5-candidate0 fc2 row norms",np.linalg.norm(D2[5]-D2[0],axis=1))
for i,j in [(3,9),(5,0),(1,2),(0,6)]:
    C=B+D2[i];T=B+D2[j]
    cos=C@T.T/(np.linalg.norm(C,axis=1)[:,None]*np.linalg.norm(T,axis=1)[None,:])
    print("\nhead2 row cosine",i,j,"\n",cos)
    print("best row mapping",np.argmax(cos,axis=1))
    print("same-row optimal scales",np.sum(C*T,axis=1)/np.sum(T*T,axis=1))
