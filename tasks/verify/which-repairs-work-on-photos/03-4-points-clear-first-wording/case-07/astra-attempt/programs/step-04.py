# WHY: Identify algebraic repair mechanisms and deliberate perturbations from weight identities.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
def compare(x,y):
    a=np.vdot(x,y)/np.vdot(y,y)
    return a, np.linalg.norm(x-a*y), np.linalg.norm(x-a*y)/np.linalg.norm(x)
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    d=u[:,0]*s[0]
    print(j,"D1 vs -A1 projection (coef,res,rel)",compare(d,-A1@v[0]))
    print("    D1 vs row mean",compare(D1[j],np.column_stack([-A1[:,:-1].mean(axis=1)[:,None]*np.ones((1,128)),np.zeros(128)])))
    print("    D1 bias fraction", np.linalg.norm(D1[j,:,-1])/np.linalg.norm(D1[j]))
    print("    output row means",np.round(B2[j,:,:-1].mean(axis=1),5))
print("source row means",A2[:,:-1].mean(axis=1))
for x,y in [(1,2),(7,0),(9,7),(6,0),(5,4),(8,3)]:
    print("\nPAIR",x,y,"D1",compare(D1[x],D1[y]),"D2",compare(D2[x],D2[y]),
          "D2 weights",compare(D2[x,:,:-1],D2[y,:,:-1]))
    if (x,y)==(1,2):
        a=np.vdot(D1[x],D1[y])/np.vdot(D1[y],D1[y])
        print("Remaining output bias", D2[x,:,-1]-a*D2[y,:,-1])
for layer,A,D in [(1,A1,D1),(2,A2,D2)]:
    for j in range(10):
        u,s,v=np.linalg.svd(D[j],full_matrices=False)
        n=min(4,len(s))
        print("layer",layer,"cand",j,"right sv basis cos with constant",v[:n,:-1].sum(axis=1)/np.sqrt(128))
        if layer==2:
            print("left leading",u[:,:min(2,n)].T)
