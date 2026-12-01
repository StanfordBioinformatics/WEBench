# WHY: Compare candidate weight edits, their singular directions, and class-wise changes using weights only.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,D in [("fc1 edits",D1),("fc2 edits",D2)]:
    F=D.reshape(10,-1)
    n=np.linalg.norm(F,axis=1)
    print(name,"cosine similarities:\n",(F@F.T)/np.outer(n,n))
    print(name,"scale relative to candidate 3:",(F@F[3])/(F[3]@F[3]))
    print(name,"fraction residual relative to candidate 3:",
          np.sqrt(np.maximum(0,1-((F@F[3])/(n*n[3]))**2)))
print("source fc2 row means",A2[:,:-1].mean(axis=1))
print("source fc2 row sums",A2[:,:-1].sum(axis=1))
print("source fc1 column mean range",A1[:,:-1].mean(axis=0).min(),A1[:,:-1].mean(axis=0).max())
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    print("\nCAND",j)
    print("d1 per-row norm min/median/max",np.quantile(np.linalg.norm(D1[j],axis=1),[0,.5,1]))
    print("d2 row norms",np.linalg.norm(D2[j],axis=1))
    print("b2 row norms",np.linalg.norm(B2[:,:-1],axis=1))
    print("b2 row means",B2[:,:-1].mean(axis=1))
    print("d1 bias norm",np.linalg.norm(D1[j,:,-1]),"b1 bias min/median/max",np.quantile(B1[:,-1],[0,.5,1]))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("d1 leading right alignment with constant, bias",np.dot(v[0,:128],np.ones(128)/np.sqrt(128)),v[0,128])
    print("d1 leading left min/mean/max",u[:,0].min(),u[:,0].mean(),u[:,0].max())
    print("d2 leading left vectors",np.linalg.svd(D2[j],full_matrices=False)[0][:,:3].T)
