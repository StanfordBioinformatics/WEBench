# WHY: Compare reconstructed weight-only repair mechanisms and identify exact interpolation relationships.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1; B2=A2+D2
np.set_printoptions(precision=5,suppress=True,linewidth=180)
base0=D2[0].copy(); base0[[4,5,7,9]]/=.55
base3=D2[3].copy(); base3[[0,1,2,3,6,8,10,11]]/=.375
# Undo candidate 1's inferred mild pair mixing, solely as a matrix comparison.
p=.11875; M=np.eye(12); M[0,0]=M[2,2]=1-p;M[0,2]=M[2,0]=p
base1=np.linalg.solve(M,B2[1])-A2
base5=D2[5].copy();base5[[4,5,8],-1]+=1.8
for name,X in [("base0",base0),("base1",base1),("base3",base3),("base5",base5),("cand8",D2[8])]:
    print(name,"norm",np.linalg.norm(X),"spectrum",np.linalg.svd(X,compute_uv=False),
          "result row means",(A2+X)[:,:128].mean(1))
print("Pairwise output edit proportionality")
items=[("base0",base0),("base1",base1),("base3",base3),("base5",base5),("cand8",D2[8])]
for i,(ni,X) in enumerate(items):
    for nj,Y in items[:i]:
        a=np.vdot(Y,X)/np.vdot(Y,Y)
        print(ni,nj,"scale",a,"residual",np.linalg.norm(X-a*Y),"cos",np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y)))
print("First-layer leading updates versus source acting on their own right directions")
for j in [0,1,2,3,5,6,7,8]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    x=-A1@v[0];y=u[:,0]*s[0]
    a=np.dot(x,y)/np.dot(x,x)
    print(j,"scale",a,"cosine",np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)),
          "residual",np.linalg.norm(y-a*x))
print("Output base0 vs candidate8 full head affine fit")
for label,rows in [("all",list(range(12))),("bully",[0,1,3,11]),("cat",[2,6,8,10]),("small",[4,5,7,9])]:
    X=np.stack([A2[rows].ravel(),D2[8,rows].ravel(),np.ones(A2[rows].size)],axis=1)
    y=(A2+base0)[rows].ravel()
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(label,coef,"residual",np.linalg.norm(y-X@coef))
np.savez("/work/mechanisms.npz",base0=base0,base1=base1,base3=base3,base5=base5)
