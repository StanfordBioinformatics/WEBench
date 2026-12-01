# WHY: Identify algebraic repair mechanisms by aligning edit factors with source weights and comparing related candidates.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,As,Bs=(z[k] for k in ["A","B","As","Bs"])
D1=As-A; D2=Bs-B
def cos(x,y):
    return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
def fit(x,y):
    c=np.vdot(x,y)/np.vdot(x,x)
    return c,np.linalg.norm(y-c*x)
print("Source A singular values",np.linalg.svd(A,compute_uv=False)[:20])
print("Source B singular values",np.linalg.svd(B,compute_uv=False))
ones=np.r_[np.ones(128)/np.sqrt(128),0.]
print("row centering norm",np.linalg.norm(np.outer(A@ones,ones)))
for j in [0,1,2,3,4,6,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCandidate",j)
    for k in range(min(np.sum(s>1e-6),3)):
        av=A@v[k]
        print("D1 component",k,"cos(u,A v)",cos(u[:,k],av),"norm(A v)",np.linalg.norm(av),
              "bias v",v[k,-1],"cos(v,ones)",cos(v[k],ones),
              "cos(u,A ones)",cos(u[:,k],A@ones))
    print("D2 projection on source B (scalar,residual)",fit(B,D2[j]))
    print("D2 columnmean norm",np.linalg.norm(D2[j].mean(axis=0)))
    print("B mean coefficient norm",np.linalg.norm(Bs[j].mean(axis=0)))
print("\nCandidate2 vs8:",fit(D1[2],D1[8]),fit(D2[2,:,:-1],D2[8,:,:-1]))
c=fit(D2[2,:,:-1],D2[8,:,:-1])[0]
print("remaining bias8",D2[8,:,-1]-c*D2[2,:,-1])
print("\nCandidate4 vs6:",fit(D1[6],D1[4]),fit(D2[6],D2[4]))
print("Candidate5 vs6 second-layer",fit(D2[6],D2[5]))
print("0 second-layer relative to 5 by row")
for k in range(12):
    print(k,fit(D2[5,k],D2[0,k]))
print("\nCandidate1 vs7 first layer:",fit(D1[7],D1[1]))
c=fit(D1[7],D1[1])[0]
print("svd D1 residual",np.linalg.svd(D1[1]-c*D1[7],compute_uv=False)[:15])
print("Candidate1 vs7 second-layer weights:",fit(D2[7,:,:-1],D2[1,:,:-1]))
print("pairwise source row cosine:\n",B@B.T/np.linalg.norm(B,axis=1)[:,None]/np.linalg.norm(B,axis=1)[None,:])
