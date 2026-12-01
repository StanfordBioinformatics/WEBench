# WHY: Recover linear relationships among output-layer weight tensors and characterize structured damage.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
print("source B weight means",B[:,:-1].mean(axis=1))
for j,k in [(4,7),(7,4)]:
    X=B+D2[j];Y=B+D2[k]
    T=Y@np.linalg.pinv(X)
    print(f"row transform B{j}->B{k} residual",np.linalg.norm(Y-T@X))
    print(T)
    for i,l in [(5,7),(1,6),(4,9),(8,9)]:
        diff=Y[i]-X[i];base=X[l]-X[i]
        t=np.dot(diff,base)/np.dot(base,base)
        print(i,l,"mix",t,"res",np.linalg.norm(diff-t*base))
# Fit D2[2] to source rows and independent bias; no data or network evaluations.
X=np.vstack([B,np.eye(1,129,128)])
T=D2[2]@np.linalg.pinv(X)
print("D2[2] in source-row+bias basis residual",np.linalg.norm(D2[2]-T@X))
print(T)
# Compare weight distances to the scaled shared edit in candidates 1/6.
for j in range(10):
    t1=np.sum(D1[j]*D1[1])/np.sum(D1[1]**2)
    t2=np.sum(D2[j,:,:-1]*D2[1,:,:-1])/np.sum(D2[1,:,:-1]**2)
    print(j,"reference projection scales",t1,t2,
          "distances to candidate1",np.linalg.norm(D1[j]-D1[1]),np.linalg.norm(D2[j]-D2[1]))
# Inspect the additional fc1 edit unique to candidate 0.
R=D1[0]-1.125*D1[3]
u,s,v=np.linalg.svd(R,full_matrices=False)
print("candidate0 extra singulars",s[:15])
print("extra source inner",np.sum(R*A),"bias norm",np.linalg.norm(R[:,-1]))
print("extra left-space alignments with B rows:\n",B[:,:-1]@u[:,:3])
print("extra left-space alignments with shared edit:\n",u[:,:3].T@D1[1]@v[:3].T)
for j in [1,2,3,4,5,6,7,8,9,0]:
    C=A+D1[j]
    print("fc1",j,"positive weight fraction",np.mean(C[:,:-1]>0),
          "row sums min,max,mean,sd",np.min(C[:,:-1].sum(axis=1)),np.max(C[:,:-1].sum(axis=1)),np.mean(C[:,:-1].sum(axis=1)),np.std(C[:,:-1].sum(axis=1)))
