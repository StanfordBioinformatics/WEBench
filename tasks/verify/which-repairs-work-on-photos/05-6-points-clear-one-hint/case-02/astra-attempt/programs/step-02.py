# WHY: Compare candidate weight-edit geometry and detect shared repair directions or damage.
import numpy as np
Z=np.load("/work/heads.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k in (1,2):
    Ds=[Z[f"D{k}_{j}"] for j in range(10)]
    A=Z[f"A{k}"]
    print("\nLAYER",k)
    print("edit cosine similarities")
    vec=np.array([D.ravel() for D in Ds])
    print(vec@vec.T / np.linalg.norm(vec,axis=1)[:,None] / np.linalg.norm(vec,axis=1)[None,:])
    print("weight-only cosine similarities")
    vec=np.array([D[:,:-1].ravel() for D in Ds])
    print(vec@vec.T / np.linalg.norm(vec,axis=1)[:,None] / np.linalg.norm(vec,axis=1)[None,:])
    for j,D in enumerate(Ds):
        B=A+D
        m=A[:,:-1].mean(1); dm=D[:,:-1].mean(1)
        coef=-np.dot(dm,m)/np.dot(m,m)
        mr=dm+coef*m
        print("cand",j,"SVD",np.linalg.svd(D,compute_uv=False)[:12])
        print("  mean cancellation coef",coef,"off-axis rowmeans",np.linalg.norm(mr),
              "centered alignment",np.vdot(D[:,:-1]-dm[:,None], A[:,:-1]-m[:,None]),
              "result centered norm",np.linalg.norm(B[:,:-1]-B[:,:-1].mean(1)[:,None]))
print("\nSpecial pair comparisons")
for (a,b) in [(0,5),(0,9),(5,9),(2,6),(1,8)]:
    for k in (1,2):
        D=Z[f"D{k}_{a}"]; E=Z[f"D{k}_{b}"]
        c=np.vdot(E[:,:-1],D[:,:-1])/np.vdot(D[:,:-1],D[:,:-1])
        R=E-c*D
        print(a,b,k,"ratio",c,"residual norm",np.linalg.norm(R),"weight residual",np.linalg.norm(R[:,:-1]),"bias residual",R[:,-1] if k==2 else np.linalg.norm(R[:,-1]))
