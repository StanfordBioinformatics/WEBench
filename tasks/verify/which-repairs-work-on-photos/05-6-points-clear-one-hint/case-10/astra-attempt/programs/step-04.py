# WHY: Recover exact weight-space scaling and mixing relationships between candidate families.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=220)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D={k:np.array([W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for j in range(10)]) for k in [1,2]}
C={1:A+D[1],2:B+D[2]}
for a,b in [(3,0),(8,0),(1,6),(5,9)]:
    print("EDIT SCALES",a,b)
    x,y=D[1][a],D[1][b]
    u,s,vt=np.linalg.svd(y,full_matrices=False)
    yr=s[0]*np.outer(u[:,0],vt[0])
    print("fc1 total fit",np.vdot(x,y)/np.vdot(y,y),"rank1 fit",np.vdot(x,yr)/np.vdot(yr,yr),
          "fc1 rank1fit residual",np.linalg.norm(x-np.vdot(x,yr)/np.vdot(yr,yr)*yr))
    for r in range(12):
        x,y=D[2][a,r,:128],D[2][b,r,:128]
        scale=x@y/(y@y)
        print(r,"scale",scale,"weight residual",np.linalg.norm(x-scale*y),
              "bias residual",D[2][a,r,-1]-scale*D[2][b,r,-1])
print("\nMap C4 -> C7",C[2][7]@np.linalg.pinv(C[2][4]))
P=C[2][7]@np.linalg.pinv(C[2][4])
print("row map residual",np.linalg.norm(C[2][7]-P@C[2][4]))
# Undo candidate 2's explicit mixing to inspect its undamaged base.
P2=np.eye(12)
for a,b in [(0,7),(1,4),(3,9)]:
    P2[a,a]=P2[b,b]=.3
    P2[a,b]=P2[b,a]=.7
T=np.linalg.solve(P2,C[2][2])
E=T-B
print("\ncandidate2 unmix means",T[:,:128].mean(1))
print("candidate2 unmix delta means",E[:,:128].mean(1))
print("candidate2 unmix delta biases",E[:,-1])
print("candidate2 unmix nonconstant delta norm",np.linalg.norm(E[:,:128]-E[:,:128].mean(1)[:,None]))
for j in [0,1,3,4,5,6,7,8,9]:
    print("\n",j,"relative-to-output-common mean norm",
          np.linalg.norm(C[2][j,:,:128].mean(1)-C[2][j,:,:128].mean())*np.sqrt(128))
print("2-base relative mean norm",np.linalg.norm(T[:,:128].mean(1)-T[:,:128].mean())*np.sqrt(128))
