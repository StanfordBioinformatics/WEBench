# WHY: Compare row-mean corrections with label-merge-related weight directions, without evaluating inputs or activations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
anchors=np.array([0,5,7]); donors=np.array([1,2,3,4,6,8,9,10,11])
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
def cos(a,b):
    return a@b/(np.linalg.norm(a)*np.linalg.norm(b))
q=B[anchors,:128].mean(0)-B[donors,:128].mean(0)
mu=A[:,:128].mean(1)
print("Source fc1 means cosine to source merge contrast:",cos(mu,q))
print("Source merge contrast norm:",np.linalg.norm(q))
print("Rows unchanged by non-centering methods:",np.where(np.linalg.norm(D1[4],axis=1)<1e-10)[0])
for j in range(10):
    step=D1[j,:,:128].mean(1)
    F=B+D2[j]
    qf=F[anchors,:128].mean(0)-F[donors,:128].mean(0)
    means=F[:,:128].mean(1)
    print("\ncandidate",j)
    print("fc1 step cosine with source merge contrast:",cos(step,q))
    print("fc1 final mean cosine with source / repaired merge contrast:",cos(mu+step,q),cos(mu+step,qf))
    print("fc2 anchor-donor mean gap:",means[anchors].mean()-means[donors].mean())
    print("fc2 centered row correlations with source:",
          [round(cos(F[r,:128]-F[r,:128].mean(),B[r,:128]-B[r,:128].mean()),4) for r in range(12)])
    print("fc2 group row-mean ranges:",[round(np.ptp(means[g]),5) for g in groups])
print("\nCandidate 2 exact fc2 mean correction fractions toward source grand mean:")
m=B[:,:128].mean(1)
print(D2[2,:,:128].mean(1)/(m.mean()-m))
print("Candidate 2 fc2 bias residual after a common shrinkage of source biases:")
print(D2[2,:,128]+.28125*B[:,128])
