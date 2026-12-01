# WHY: Project edits onto directions extracted from supplied weights, as allowed for weight-only alignment analysis.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
dirs={}
for j in [0,3,4]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    dirs[j]=v[0]
print("right direction inner products")
print(np.array([[dirs[i]@dirs[j] for j in dirs] for i in dirs]))
for k,r in dirs.items():
    E=np.stack([d@r for d in D1])
    norms=np.linalg.norm(E,axis=1)
    print("direction",k,"projected edit norms",norms)
    print("projected edit cosine matrix\n",(E@E.T)/np.outer(norms,norms))
print("rank-one left direction cross-similarities")
left=[]
for j in [0,3,4]:
    left.append(np.linalg.svd(D1[j],full_matrices=False)[0][:,0])
print(np.array(left)@np.array(left).T)
print("candidate 5 residual alignment")
R=D1[5]-D1[0]
for j in [6,8]:
    print(j,"residual cosine",np.vdot(R,D1[j])/(np.linalg.norm(R)*np.linalg.norm(D1[j])))
print("candidate 7 best two-component weight-space fits")
for basis in [[D1[0]],[D1[0],R],[D1[0],D1[4]],[D1[0],D1[8]]]:
    X=np.stack([q.ravel() for q in basis],axis=1)
    c=np.linalg.lstsq(X,D1[7].ravel(),rcond=None)[0]
    print(c,np.linalg.norm(D1[7].ravel()-X@c))
