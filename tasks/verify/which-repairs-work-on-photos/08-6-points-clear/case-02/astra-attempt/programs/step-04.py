# WHY: Identify algebraic repair mechanisms and exceptional changes from weight relationships, without evaluating inputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
def relfit(X,Y):
    c=np.vdot(X,Y)/np.vdot(X,X)
    return c,np.linalg.norm(Y-c*X)
for i,j in [(0,9),(0,5),(8,1),(6,2)]:
    print("relation",i,j,"D1",relfit(D1[i],D1[j]),"D2",relfit(D2[i],D2[j]))
    c,_=relfit(D1[i],D1[j])
    print("D1 residual spectrum",np.linalg.svd(D1[j]-c*D1[i],compute_uv=False)[:12])
    c,_=relfit(D2[i][:,:-1],D2[j][:,:-1])
    print("D2 weights proportional",c,np.linalg.norm(D2[j][:,:-1]-c*D2[i][:,:-1]))
    print("D2 bias residual", D2[j][:,-1]-c*D2[i][:,-1])
for j in [0,3,4,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    r=v[0]
    print("rank1",j,"D1 versus -A right projection", relfit(-np.outer(A@r,r),D1[j]))
    print("right cosine ones",r.sum()/np.sqrt(len(r)),
          "right source A singular cosines",np.linalg.svd(A,full_matrices=False)[2][:6]@r)
print("fc2 weight row sums")
print("src",B[:,:-1].sum(axis=1))
for j in range(10):
    C=B+D2[j]
    print(j,C[:,:-1].sum(axis=1))
print("fc1 average row and column statistics")
for j in [-1]+list(range(10)):
    C=A if j==-1 else A+D1[j]
    print(j, "mean/std",C[:,:-1].mean(),C[:,:-1].std(),"rowmean norm",np.linalg.norm(C[:,:-1].mean(axis=1)),
          "bias norm",np.linalg.norm(C[:,-1]),"bias mean",C[:,-1].mean())
print("source last convolution bias statistics")
for name in ["conv6_b","attn_q"]:
    t=W[name]
    print(name,t.min(),t.max(),t.mean(),t.std(),np.linalg.norm(t))
