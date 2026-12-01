# WHY: Analyze rank-one weight-update interactions and exact row mixing, not activations for any input.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/head_analysis.npz'); A,B,D1,D2=[z[k] for k in ['A','B','D1','D2']]
for j in [0,4,5,6,7,8]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,0]; v=vt[0]
    if v[:-1].sum()<0:
        u=-u; v=-v
    # Positive/negative parts of the update's left singular vector are weight-derived directions.
    up=np.maximum(u,0); un=np.maximum(-u,0)
    print("\ncandidate",j,"principal singular value",s[0],
          "positive/negative direction norms",np.linalg.norm(up),np.linalg.norm(un))
    for name,Q in [('source',B),('edit',D2[j]),('repaired',B+D2[j])]:
        p=Q[:,:-1]@up
        q=Q[:,:-1]@un
        print(name,"centered positive-direction projection",p-p.mean(),
              "centered negative-direction projection",q-q.mean())
# Remove the identified bias-only damage from candidate 5 to obtain its undamaged weight reference.
C=B+D2[5]
C=C.copy(); C[[0,5,9,11],-1]+=0.225
T=B+D2[8]
for a,b in [(0,7),(6,10)]:
    d=C[b]-C[a]
    t=np.dot(T[a]-C[a],d)/np.dot(d,d)
    print("Candidate 8 mixing pair",a,b,"fraction",t,
          "residual",np.linalg.norm(T[a]-C[a]-t*d),
          np.linalg.norm(T[b]-C[b]+t*d))
