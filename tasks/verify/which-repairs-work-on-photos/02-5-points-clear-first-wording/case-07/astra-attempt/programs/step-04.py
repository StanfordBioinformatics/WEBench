# WHY: Decompose candidate edits into weight-space components and compare their shared algebraic structure.
import numpy as np
D=np.load("/work/heads.npz")
A,B,As,Bs,DA,DB=[D[k] for k in ["A","B","As","Bs","DAs","DBs"]]
np.set_printoptions(precision=5,suppress=True,linewidth=150)
def proj(X,Y):
    c=np.vdot(X,Y)/np.vdot(Y,Y)
    return c,np.linalg.norm(X-c*Y)
print("Distances to cand2 (fc1, fc2)")
for j in range(10):
    print(j,np.linalg.norm(As[j]-As[2]),np.linalg.norm(Bs[j]-Bs[2]),
          "source edit cos",np.vdot(A,DA[j])/np.linalg.norm(A)/np.linalg.norm(DA[j]),
          np.vdot(B,DB[j])/np.linalg.norm(B)/np.linalg.norm(DB[j]))
print("\nPair relations and residual spectra")
for i,j in [(8,2),(5,3),(7,4),(1,6),(4,6),(0,9)]:
    for X,label in [(DA,"A"),(DB,"B")]:
        # Compare separately without the bias columns.
        c,r=proj(X[i][:,:-1],X[j][:,:-1])
        res=X[i]-c*X[j]
        print(i,j,label,"coef",c,"nonbias residual",r,"bias",np.round(res[:,-1],4) if label=="B" else np.linalg.norm(res[:,-1]))
        print("residual sv",np.linalg.svd(res,compute_uv=False)[:15])
print("\nRank-one fc1 directions relative to source and cand2")
for j in [0,1,3,9]:
    u,s,v=np.linalg.svd(DA[j],full_matrices=False)
    u=u[:,0]; v=v[0]
    if np.mean(v)<0: u=-u; v=-v
    for name,a in [("source",A),("cand2",As[2])]:
        av=a@v
        print(j,name,"A*v norm",np.linalg.norm(av),"left cosine",np.dot(av,u)/np.linalg.norm(av),
              "A*v parallel",np.dot(av,u),"perpendicular",np.linalg.norm(av-u*np.dot(av,u)))
    print("v",v)
print("\nfc2 edit row norms and row sums")
for j in range(10):
    print(j,"nonbias row norms",np.linalg.norm(DB[j][:,:-1],axis=1))
    print("bias edits",DB[j][:,-1])
    print("column sum norm",np.linalg.norm(DB[j].sum(0)))
