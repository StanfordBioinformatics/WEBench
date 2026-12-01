# WHY: Recover algebraic relationships among candidate weight edits and detect explicit damage transformations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2,H1,H2=[z[k] for k in ["A","B","D1","D2","H1","H2"]]
C=D2[9]/.55
print("Candidate 8 minus inferred common D2, nonbias norm",np.linalg.norm((D2[8]-C)[:,:-1]))
print("Candidate 8 minus common D2 biases",(D2[8]-C)[:,-1])
print("Candidate 2 minus common D2 row norms",np.linalg.norm(D2[2]-C,axis=1))
print("Candidate 7 minus common D2 row norms",np.linalg.norm(D2[7]-C,axis=1))
BC=B+C
for i in [2,7]:
    # This least-squares comparison is between weight matrices only.
    R=H2[i]@np.linalg.pinv(BC)
    print("Row mapping from common head to candidate",i,"\n",R)
    print("mapping residual",np.linalg.norm(H2[i]-R@BC))
print("Source column means by output",B[:,:-1].mean(axis=1))
print("Candidate1 column means by output",H2[1,:,:-1].mean(axis=1))
v=np.r_[np.ones(128)/np.sqrt(128),0]
Av=A@v
coef=-np.vdot(D1[1],np.outer(Av,v))/np.linalg.norm(np.outer(Av,v))**2
print("Candidate1 input mean removal coefficient/residual",coef,np.linalg.norm(D1[1]+coef*np.outer(Av,v)))
print("Candidate1 D2 column stds/means",D2[1,:,:-1].std(axis=1),D2[1,:,:-1].mean(axis=1))
print("Candidate1 D2 biases",D2[1,:,-1])
for i in [0,3,5,6]:
    factor={0:1.6/1.09,3:1.6/.77,5:1,6:2.1/.77}[i]
    ref=D2[4] if i==0 else D2[5]
    rem=D2[i]-factor*ref
    print("D2 family residual",i,"weight norm",np.linalg.norm(rem[:,:-1]),"bias",rem[:,-1])
# Save weight-derived common edit directions.
np.savez("/work/families.npz", C1=D1[2], C2=C, F1=D1[5]/1.6, F2=D2[5]/.77,
         G1=D1[4]/1.09, G2=D2[4]/1.09)
