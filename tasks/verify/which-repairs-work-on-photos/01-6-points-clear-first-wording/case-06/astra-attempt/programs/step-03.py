# WHY: Measure weight-only class geometry and relationships among repair directions.
import numpy as np
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    C=B2[:,:-1]; mu=C.mean(axis=1)
    print("\n",j,"fc1 row sums norm",np.linalg.norm(B1[:,:-1].sum(axis=1)),"bias norm",np.linalg.norm(B1[:,-1]))
    print("fc2 row means",mu)
    print("fc2 centered class row norms",np.linalg.norm(C-C.mean(axis=0),axis=1))
    print("fc2 column mean norm",np.linalg.norm(C.mean(axis=0)))
    print("fc2 group contrast norms",[np.linalg.norm(C[g]-C[g].mean(axis=0)) for g in groups])
    print("fc2 all-ones contrasts",[np.round(mu[g]-mu[g].mean(),4) for g in groups])
print("\nEdit leading-direction alignments:")
for i,j in [(0,1),(0,3),(0,4),(0,2),(2,3),(2,4),(3,4)]:
    ui,si,vi=np.linalg.svd(D1[i],full_matrices=False)
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    print(i,j,"U top3 overlap\n",ui[:,:3].T@uj[:,:3],"\nV top3 overlap\n",vi[:3]@vj[:3].T)
print("\nLayer2 rank-one/two details")
for j in [1,3,4,5]:
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    print("candidate",j,"U leading 3:\n",u[:,:3])
    print("V mean / bias / std:",v[:3,:-1].mean(axis=1),v[:3,-1],v[:3,:-1].std(axis=1))
    print("fraction of V spanned by A2:",np.linalg.norm(v[:3]@np.linalg.pinv(A2)@A2,axis=1))
print("\nExact difference 2-8 row norms:",np.linalg.norm(D2[2]-D2[8],axis=1))
print("difference 2-8, rows 0,4,9,10 bias", (D2[2]-D2[8])[[0,4,9,10],-1])
for j in [2,8]:
    for i in [0,4,9,10]:
        b=(A2+D2[j])[i]
        for k in [0,1,3,4,7,9,10]:
            a=(A2+D2[3])[k]
            if i==k or np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))>.9:
                print("row comparison candidate",j,"row",i,"cand3 row",k,"cos",np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
