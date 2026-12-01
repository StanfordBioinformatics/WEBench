# WHY: Identify algebraic repair mechanisms and differences between related candidates, using only weight products and decompositions.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
one=np.r_[np.ones(128),0.]
print("source fc1 row sums stats",np.min(A1@one),np.max(A1@one),np.mean(A1@one),np.std(A1@one))
for j in range(10):
    B1,B2=A1+D1[j],A2+D2[j]
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\ncand",j)
    print("fc1 first-right stats",np.min(v[0,:128]),np.max(v[0,:128]),"bias",v[0,-1],"cosones",v[0]@one/np.linalg.norm(one))
    print("fc1 left vs source rowsum",np.corrcoef(u[:,0],A1@one)[0,1])
    print("D1 vs A1",np.sum(D1[j]*A1)/(np.linalg.norm(D1[j])*np.linalg.norm(A1)))
    print("fc1 sums stats",np.min(B1@one),np.max(B1@one),np.mean(B1@one),np.std(B1@one))
    print("D2 bias",D2[j,:,-1])
    u,s,v=np.linalg.svd(D2[j,:,:128],full_matrices=False)
    print("D2 weights first-right cosones",v[0].sum()/np.sqrt(128),"singular",s[:5])
    print("D2 weights first-left",u[:,0])
    print("D2 source cos",np.sum(D2[j]*A2)/(np.linalg.norm(D2[j])*np.linalg.norm(A2)))
for a,b in [(0,8),(1,7),(4,5),(4,9),(2,3)]:
    print("\nPAIR",a,b)
    for name,D in [('D1',D1),('D2',D2)]:
        x,y=D[a].ravel(),D[b].ravel()
        scale=x@y/(x@x)
        print(name,"scale",scale,"resid",np.linalg.norm(y-scale*x),
              "difference rank",np.linalg.svd(D[b]-D[a],compute_uv=False)[:12])
# Test whether the 4->9 change is solely linear mixing of output rows.
B=A2+D2[4]; C=A2+D2[9]
T=C@np.linalg.pinv(B)
print("\n4->9 row-mix residual",np.linalg.norm(C-T@B),"T\n",T)
