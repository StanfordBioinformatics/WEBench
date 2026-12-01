# WHY: Recover exact edit strengths and compare low-rank corrections to the broad repair directions.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/heads.npz"); A,B,D,E,P,Q=[Z[k] for k in ["A","B","D","E","P","Q"]]
def cos(a,b): return np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
print("candidate3 vs candidate6 weight-edit scales per output row")
for i in range(12):
    x=E[6,i,:128]; y=E[3,i,:128]
    scale=x@y/(x@x)
    print(i,scale,np.linalg.norm(y-scale*x))
for j in [1,2,3,4,5,6,7]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    vv=v[0]
    left=u[:,0]*s[0]
    print("\nCandidate",j,"first fc1 correction vs broad repairs")
    for k in [0,8]:
        projected=D[k]@vv
        print("broad",k,"cos",cos(left,projected),"scale",left@projected/(projected@projected),"residual",np.linalg.norm(left-projected))
    print("left vs source row means",cos(left,A[:,:128].mean(axis=1)))
    print("right vs source col mean",cos(vv[:128],A[:,:128].mean(axis=0)))
    print("right cosine with mean-axis",vv[:128].sum()/np.sqrt(128))
# Recover the unattenuated broad output repair from candidates 0 and 9.
F=Q[0].copy()
F[[4,5,7,9]]=B[[4,5,7,9]]+(Q[0,[4,5,7,9]]-B[[4,5,7,9]])/0.55
mix=(Q[9,8]-F[8])@(F[9]-F[8])/np.linalg.norm(F[9]-F[8])**2
print("\ncandidate9 pair mixing",mix,"residual",
      np.linalg.norm(Q[9,8]-((1-mix)*F[8]+mix*F[9])),
      np.linalg.norm(Q[9,9]-(mix*F[8]+(1-mix)*F[9])))
print("Broad full-repair output means",F[:,:128].mean(axis=1))
np.save("/work/broad_full_output.npy",F)
# Analyze the shared suppressor row and incoming weight means, not any activations.
supp=[1,2,3,4,5,6,9,10,11]; targets=[0,7,8]
for label,mat in [("source",B),("broad",F),("cand7",Q[7]),("cand2",Q[2])]:
    contrast=mat[supp,:128].mean(axis=0)-mat[targets,:128].mean(axis=0)
    print(label,"suppression contrast norm",np.linalg.norm(contrast),
          "alignment with source fc1 rowmeans",cos(contrast,A[:,:128].mean(axis=1)),
          "contrast mean",contrast.mean())
print("source neuron rowmean vs broad rowmean cosine",cos(A[:,:128].mean(axis=1),P[0,:,:128].mean(axis=1)))
print("Fc1 exactly untouched rows by repair")
for j in range(10):
    print(j,np.where(np.linalg.norm(D[j],axis=1)<1e-9)[0])
