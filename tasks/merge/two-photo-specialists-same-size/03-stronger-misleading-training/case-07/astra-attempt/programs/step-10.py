# WHY: Project weight updates away from output-weight class directions and inspect the remaining weight-space structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=210)
save={}
for p in ["A","B"]:
    D=W[p+"_fc1_w"]-W["base_fc1_w"]
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    U,s,V=np.linalg.svd(C,full_matrices=False)
    Q=V[:7].T
    R=D-Q@(Q.T@D)
    u,s,v=np.linalg.svd(R,full_matrices=False)
    print("\n",p,"residual singular values",s[:16])
    print("top left coefficients",u[:,0]*s[0])
    print("top right",v[0])
    for j in range(3):
        direction=v[j]
        print("direction",j,"positive fraction",np.mean(direction>0),"sum",direction.sum())
        print("fc1 row projections",W[p+"_fc1_w"]@direction)
    save[p+"_residual_left"]=u[:,:4]*s[:4]
    save[p+"_residual_right"]=v[:4]
    print("fc1 row delta cosines versus mean delta")
    mean=D.mean(0)
    cos=D@mean/np.linalg.norm(D,axis=1)/np.linalg.norm(mean)
    print(cos)
    print("mean delta",mean)
np.savez("/work/weight_directions.npz",**save)
