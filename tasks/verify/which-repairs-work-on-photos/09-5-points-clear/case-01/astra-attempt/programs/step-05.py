# WHY: Identify algebraic projection mechanisms in candidate matrices and compare repair scales.
import numpy as np
Z=np.load("/work/heads.npz"); A,B=Z["A"],Z["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
one=np.r_[np.ones(128)/np.sqrt(128),0.]
dirs={"uniform":one, "bias":np.eye(129)[-1]}
for j in [0,1,3,6,8,9]:
    u,s,v=np.linalg.svd(Z[f"D1_{j}"],full_matrices=False)
    dirs[f"v{j}"]=v[0]
    print("CAND",j,"first component",s[0])
    for name,q in dirs.items():
        t=A@q
        print(name,"u alignment",np.dot(t,u[:,0])/np.linalg.norm(t),
              "v alignment",np.dot(v[0],q))
    p=np.linalg.lstsq(A,u[:,0],rcond=None)[0]
    print("minimum norm preimage u",np.linalg.norm(p),"uniform alignment",p@one/np.linalg.norm(p),
          "v alignment",p@v[0]/np.linalg.norm(p))
for j in [0,1,3,6,8]:
    print("\nD2",j)
    D=Z[f"D2_{j}"]
    u,s,v=np.linalg.svd(D,full_matrices=False)
    print("s",s[:6])
    print("left",u[:,:3])
    print("right sign fractions",np.mean(v[:4,:-1]>0,axis=1),"right bias",v[:4,-1],
          "right uniform projection",v[:4]@one)
    print("row cosine",D@D.T/np.linalg.norm(D,axis=1)[:,None]/np.linalg.norm(D,axis=1)[None,:])
print("\nSource vs candidate linear weight-composition statistics (not network evaluations)")
for j in [-1]+list(range(10)):
    H1=A if j<0 else A+Z[f"D1_{j}"]
    H2=B if j<0 else B+Z[f"D2_{j}"]
    C=H2[:,:-1]@H1
    C[:,-1]+=H2[:,-1]
    print(j,"composition row sums",C[:,:-1].sum(axis=1),
          "composition bias",C[:,-1])
