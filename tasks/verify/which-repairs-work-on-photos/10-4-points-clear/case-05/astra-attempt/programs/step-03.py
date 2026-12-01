# WHY: Identify algebraic transformations and isolated damage by comparing weights only.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,H1,H2,D1,D2=[z[k] for k in ["A","B","H1","H2","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,M in [("fc1 source",A),("fc2 source",B)]:
    u,s,v=np.linalg.svd(M,full_matrices=False)
    print(name,"singular values",s[:15])
    if name.startswith("fc1"):
        for j in [0,1,3,4,5,8]:
            ud,sd,vd=np.linalg.svd(D1[j],full_matrices=False)
            print("cand",j,"right overlap with source leading 5",vd[:2]@v[:5].T,
                  "left overlap",ud[:,:2].T@u[:,:5])
            print("delta/source ray",np.vdot(D1[j],A)/np.vdot(D1[j],D1[j]))
print("fc1 row-sum statistics (mean/std/norm of negative row sums)")
for j,M in [(-1,A)]+list(enumerate(H1)):
    r=M[:,:-1].sum(1)
    print(j,np.mean(r),np.std(r),np.linalg.norm(np.minimum(r,0)),
          "bias norm",np.linalg.norm(M[:,-1]))
# Recover a common second-layer edit direction from matching, unmodified weights.
t=np.vdot(D2[9,:,:-1],D2[4,:,:-1])/np.vdot(D2[4,:,:-1],D2[4,:,:-1])
E=D2[9]/t
C=B+E
print("family C candidate9 second-layer strength",t)
print("C4 minus recovered base row residual norms",np.linalg.norm(H2[4]-C,axis=1))
print("C4 minus recovered base biases",H2[4,:,-1]-C[:,-1])
for j in [6,8]:
    M=H2[j]@np.linalg.pinv(C)
    print("candidate",j,"class mixing relative to base",M)
    print("class mixing residual norm",np.linalg.norm(H2[j]-M@C))
    row_t=np.einsum("ij,ij->i",D2[j],E)/np.einsum("ij,ij->i",E,E)
    print("per-row edit strengths",row_t)
    print("per-row proportional residual",np.linalg.norm(D2[j]-row_t[:,None]*E,axis=1))
t23=np.vdot(D1[2],D1[3])/np.vdot(D1[3],D1[3])
print("family B ratio 2/3",t23,"resid1",np.linalg.norm(D1[2]-t23*D1[3]))
R=D2[2]-t23*D2[3]
print("family B extra damage norm weights",np.linalg.norm(R[:,:-1]),"bias",R[:,-1])
print("family A ratios relative to candidate7")
for j in [1,5,7]:
    print(j,"D1 projection ratio",np.vdot(D1[j],D1[7])/np.vdot(D1[7],D1[7]),
          "D2 ratio",np.vdot(D2[j],D2[7])/np.vdot(D2[7],D2[7]))
np.savez("/work/families.npz", EC=E, BC=C, t9=t, t23=t23)
