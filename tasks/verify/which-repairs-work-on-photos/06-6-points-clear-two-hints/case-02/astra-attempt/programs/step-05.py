# WHY: Identify algebraic structure in the edits by comparing their singular directions with source weights and other edits.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz")
for k,S in [(1,Z["A"]),(2,Z["B"])]:
    u,s,v=np.linalg.svd(S,full_matrices=False)
    print("\nLayer",k,"source singular values",s[:16])
    print("j: edit dot source / ||edit||^2, norm repaired, leading edit/source directional alignment")
    for j in range(10):
        D=Z[f"D{k}_{j}"]
        du,ds,dv=np.linalg.svd(D,full_matrices=False)
        left=np.abs(u.T@du[:,0])
        right=np.abs(v@dv[0])
        print(j, np.sum(D*S)/np.sum(D*D),np.linalg.norm(S+D),
              "best source L",np.argmax(left),left.max(),"R",np.argmax(right),right.max())
    if k==1:
        print("Rank1 editing operators: ||D - a*S vvT||/||D||")
        for j in [0,3,4,9]:
            D=Z[f"D{k}_{j}"]
            du,ds,dv=np.linalg.svd(D,full_matrices=False)
            P=np.outer(S@dv[0],dv[0])
            a=np.sum(D*P)/np.sum(P*P)
            print(j,a,np.linalg.norm(D-a*P)/np.linalg.norm(D))
        for base in [1,2,5,7,8]:
            D=Z[f"D1_{base}"]
            du,ds,dv=np.linalg.svd(D,full_matrices=False)
            print("Base",base,": rank1 alignments [0,3,4] (left, right, rank1 fit residual)")
            for j in [0,3,4]:
                F=Z[f"D1_{j}"]
                fu,fs,fv=np.linalg.svd(F,full_matrices=False)
                rank1=np.outer(du[:,0]*ds[0],dv[0])
                a=np.sum(F*rank1)/np.sum(rank1**2)
                print(j,abs(du[:,0]@fu[:,0]),abs(dv[0]@fv[0]),np.linalg.norm(F-a*rank1)/np.linalg.norm(F))
print("\nCandidate2 vs candidate6 bias discrepancy after weight scaling")
for k in [1,2]:
    diff=Z[f"D{k}_2"]-Z[f"D{k}_6"]/0.875
    print("layer",k,"weight norm",np.linalg.norm(diff[:,:-1]),"bias diff",diff[:,-1])
