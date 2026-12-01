# WHY: Analyze weight distributions and exact algebraic relationships among the repair families.
import numpy as np
z=np.load("/work/head_analysis.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
supp=[0,1,2,3,5,7,8,9,10]; targ=[4,6,11]
for j in [0,1,3,4,6,8]:
    print("\nCAND",j)
    print("fc2 suppressed entry quantiles",np.quantile(E[j,supp,:-1],[0,.01,.1,.25,.5,.75,.9,.99,1]))
    print("fc2 suppressed negative fraction",np.mean(E[j,supp,:-1]<0))
    print("fc1 entry quantiles",np.quantile(D[j,:,:-1],[0,.01,.1,.25,.5,.75,.9,.99,1]))
    print("fc1 negative fraction",np.mean(D[j,:,:-1]<0))
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    print("D top left quantiles",np.quantile(u[:,0],[0,.1,.5,.9,1]))
    print("D top right quantiles",np.quantile(v[0,:-1],[0,.1,.5,.9,1]),"bias component",v[0,-1])
    print("D right cos to uniform",np.sum(v[0,:-1])/np.sqrt(128))
    print("D left cos to A rowmeans",np.dot(u[:,0],A[:,:-1].mean(1))/np.linalg.norm(A[:,:-1].mean(1)))
    print("D left cos to B target-supp contrast",
          np.dot(u[:,0],B[targ,:-1].mean(0)-B[supp,:-1].mean(0))/np.linalg.norm(B[targ,:-1].mean(0)-B[supp,:-1].mean(0)))
    print("E distance from source fc2 row span",np.linalg.norm(E[j]-E[j]@np.linalg.pinv(B)@B)/np.linalg.norm(E[j]))
    print("E suppressed within-group edit differences",[[round(np.linalg.norm(E[j,a]-E[j,b]),6) for a,b in zip([x for x in g if x in supp][:-1],[x for x in g if x in supp][1:])] for g in groups])
print("\nSource and candidate row-sum summaries (fc1 columns, fc2 columns)")
for j in [-1]+list(range(10)):
    Aj=A if j==-1 else A+D[j]; Bj=B if j==-1 else B+E[j]
    print(j,"fc1 mean",Aj[:,:-1].mean(),"fc1 rowmean norm",np.linalg.norm(Aj[:,:-1].mean(1)),
          "fc2 rowmean norm",np.linalg.norm(Bj[:,:-1].mean(1)),"fc2 colmean norm",np.linalg.norm(Bj[:,:-1].mean(0)))
print("\nCandidate0 and4 fc2 relation within groups")
for g in groups:
    a=E[0,g].ravel(); b=E[4,g].ravel(); s=a@b/(a@a)
    print(g,s,np.linalg.norm(b-s*a))
print("\nCandidate5 and8 fc2 weights relation")
for g in groups:
    a=E[5,g,:-1].ravel(); b=E[8,g,:-1].ravel(); s=a@b/(a@a)
    print(g,s,np.linalg.norm(b-s*a))
