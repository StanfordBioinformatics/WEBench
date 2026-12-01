# WHY: Decompose the conv4 matrix into class-aligned weight outer products and nuisance structure.
import numpy as np
z=np.load("/work/weights.npz")
b=np.load("/work/boundary_diag.npz")
q=np.load("/work/weightdiag.npz")
K3=z["conv3_w"].reshape(96,-1); G=K3@K3.T
def grouped(a):
    out=np.zeros_like(a)
    for g in range(4):
        s=slice(g*24,(g+1)*24); out[s,s]=a[s,s]
    return out
nuis=[]
for g in range(4):
    M=np.zeros((96,96)); s=slice(g*24,(g+1)*24)
    M[s,s]=np.eye(24); nuis.append(M)
    M=np.zeros((96,96)); M[s,s]=1; nuis.append(M)
nuis.append(grouped(G))
nuis.append(grouped(b["S5"].T@b["S5"]))
for name in ["linear","positive_head","guided6","guided5"]:
    D=b[name]
    print("\n",name)
    for covpower in [0.,.5,1.]:
        vals,U=np.linalg.eigh(G)
        cov=(U*np.maximum(vals,1e-8)**covpower)@U.T
        Ds=D@cov; Ds/=np.linalg.norm(Ds,axis=1,keepdims=True)
        outer=[grouped(np.outer(D[j],Ds[j])) for j in range(16)]
        allm=outer+nuis
        A=np.array([M.ravel() for M in allm]).T
        norms=np.linalg.norm(A,axis=0); A=A/norms
        for reg in [.03,.3]:
            cf=np.linalg.solve(A.T@A+reg*np.eye(len(allm)),A.T@b["C"].ravel())
            print("cov/reg",covpower,reg,"class terms",np.round(cf[:16],2),
                  "lowest",np.argsort(cf[:16])[:6])
# Recheck bias anomalies with nonuniform moments from untouched conv5, boundary corrected.
S5=b["S5"]; c=S5.sum(1); mu0=-(c@z["conv5_b"])/(c@c)
for reg in [.1,1.]:
    m=np.linalg.solve(S5.T@S5+reg*np.eye(96),-S5.T@z["conv5_b"]+reg*mu0*np.ones(96))
    print("boundary-corrected conv5 moment",reg,np.round([m.mean(),m.std(),m.min(),m.max()],3))
    for shift in [.1,.2,.3]:
        r=z["conv4_b"]+b["C"]@(m-shift)
        for name in ["linear","guided6"]:
            D=b[name]
            cf=np.linalg.solve(D@D.T+.5*np.eye(16),D@r)
            print(name,"reg/shift",reg,shift,np.round(cf,2),"lowest",np.argsort(cf)[:5])
