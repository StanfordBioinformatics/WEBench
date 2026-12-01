# WHY: Decompose edits against source weights and isolate inter-candidate changes using matrix algebra only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/head_analysis.npz'); A,B,D1,D2=[z[k] for k in ['A','B','D1','D2']]
print("Source singulars A:",np.linalg.svd(A,compute_uv=False)[:20])
print("Source singulars B:",np.linalg.svd(B,compute_uv=False))
for j in [0,1,2,3,4,5,6,7,8,9]:
    d=D1[j]
    u,s,vt=np.linalg.svd(d,full_matrices=False)
    print("\nCAND",j)
    print("D1 contraction optimum t:",-np.sum(A*d)/np.sum(d*d))
    print("D2 contraction optimum t:",-np.sum(B*D2[j])/np.sum(D2[j]*D2[j]))
    for k in range(min(3,np.sum(s>1e-5))):
        v=vt[k]; w=u[:,k]
        print("D1",k,"s",s[k],"v range/mean/bias",v[:-1].min(),v[:-1].max(),v[:-1].mean(),v[-1],
              "u range/mean",w.min(),w.max(),w.mean(),
              "source parallel coeff",w@A@v,"Av norm",np.linalg.norm(A@v),
              "uA norm",np.linalg.norm(w@A))
    print("D2 row edit norms",np.linalg.norm(D2[j],axis=1))
for a,b in [(0,3),(0,6),(1,7),(4,5),(4,8),(4,9),(5,8)]:
    print("\nPAIR",a,b)
    for ds,name in [(D1,'D1'),(D2,'D2')]:
        t=np.sum(ds[a]*ds[b])/np.sum(ds[a]*ds[a])
        E=ds[b]-t*ds[a]
        print(name,"scalar",t,"residual norm",np.linalg.norm(E),
              "residual row norms",np.linalg.norm(E,axis=1) if name=='D2' else np.linalg.svd(E,compute_uv=False)[:5])
    E=D2[b]-D2[a]
    print("raw D2 difference row norms",np.linalg.norm(E,axis=1))
    print("raw D2 difference biases",E[:,-1])
