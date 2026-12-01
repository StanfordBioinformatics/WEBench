# WHY: Identify algebraic repair mechanisms by decomposing edits against source weights and group contrasts.
import numpy as np
Z=np.load('/work/weight_heads.npz')
A,B=Z['A'],Z['B']
D1=[Z[f'D1_{j}'] for j in range(10)]
D2=[Z[f'D2_{j}'] for j in range(10)]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
targets=[4,11,6]
m=np.r_[np.ones(128)/np.sqrt(128),0.]
u=A@m
print("fc1 uniform component norm",np.linalg.norm(u))
for j in range(10):
    d=D1[j]
    uu,s,v=np.linalg.svd(d,full_matrices=False)
    coef=-np.sum(d*np.outer(u,m))/np.dot(u,u)
    print("D1",j,"uniform-removal coefficient",coef,"residual",np.linalg.norm(d+coef*np.outer(u,m)),
          "top V uniform cosine",v[0]@m,"top U u cosine",uu[:,0]@u/np.linalg.norm(u),
          "bias fraction",np.linalg.norm(d[:,-1])/np.linalg.norm(d))
    # Least squares between weight matrices only: is the edit a transformation of fc2 rows?
    T=d@np.linalg.pinv(B)
    print("   fraction in source fc2 rowspace",np.linalg.norm(T@B)/np.linalg.norm(d))
for j in range(10):
    d=D2[j]
    L=d@np.linalg.pinv(B)
    res=d-L@B
    print("\nD2",j,"fraction in fc2 rowspace",np.linalg.norm(L@B)/np.linalg.norm(d),
          "row residuals",np.linalg.norm(res,axis=1))
    if j in [5,6]:
        print("left transformation",L)
        print("residual singular values",np.linalg.svd(res,compute_uv=False))
        print("residual row means",res[:,:-1].mean(1),"biases",res[:,-1])
for g,t in zip(groups,targets):
    non=[i for i in g if i!=t]
    for j in [5,6]:
        R=(B+D2[j])[g]
        print("candidate",j,"group",g,"row dot products\n",R@R.T)
print("D2_2 minus 32/15 D2_3, entries >1e-8")
rr=D2[2]-32/15*D2[3]
ix=np.argwhere(abs(rr)>1e-8)
print([(tuple(i),rr[tuple(i)]) for i in ix])
print("D2_7 minus D2_8: row norms, bias")
rr=D2[7]-D2[8]
print(np.linalg.norm(rr,axis=1),rr[:,-1])
print("D1_8 minus D1_7 singular values",np.linalg.svd(D1[8]-D1[7],compute_uv=False)[:15])
