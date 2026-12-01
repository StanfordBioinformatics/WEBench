# WHY: Recover weight-space scalings and mixing relationships; all least-squares calculations are between supplied weight tensors.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("source fc1 singular values",np.linalg.svd(A1,compute_uv=False)[:15])
for j in [0,1,2,4,6,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    av=A1@v[0]
    atu=A1.T@u[:,0]
    print(j,"s1",s[0],"u.A.v",u[:,0]@av,
          "A.v cos u",u[:,0]@av/np.linalg.norm(av),
          "A.T.u cos v",v[0]@atu/np.linalg.norm(atu))
for a,b in [(4,5),(4,9),(0,4),(0,5),(1,7)]:
    print("\nD2 rowwise",a,b)
    for r in range(12):
        x,y=D2[a,r],D2[b,r]
        c=x@y/(x@x)
        print(r,"scale",c,"relative residual",np.linalg.norm(y-c*x)/(np.linalg.norm(y)+1e-30))
# Compare candidate4's output-weight direction to candidate0's, allowing classwise scaling.
print("\nBias and weight norms for D2")
for j in [0,4,5,8,9]:
    print(j,"row norm",np.linalg.norm(D2[j],axis=1))
# Test candidate9 against the unmixed group-strength version suggested by the preceding ratios.
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
sc=np.ones(12)
sc[groups[0]+groups[1]]=4.3
B=A2+sc[:,None]*D2[4]
C=A2+D2[9]
T=C@np.linalg.pinv(B)
print("candidate9 inferred base residual",np.linalg.norm(C-T@B))
print("candidate9 inferred mix\n",T)
