# WHY: Inspect class-coherent weight updates to distinguish conv6 use from auxiliary shrinkage.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for p in ["A","B"]:
    q=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    f=W[p+"_fc1_w"]
    df=f-W["base_fc1_w"]
    for label,a in [("delta",df),("final",f)]:
        sal=np.linalg.norm(q@a,axis=0)
        save[p+"_c_class_"+label]=sal
        order=np.argsort(sal)
        print(p,label,"class-coherent column norms",sal[order])
        print("indices",order)
    # Normalize the outgoing head before projection to remove singular-value anisotropy.
    u,s,v=np.linalg.svd(q,full_matrices=False)
    basis=v[:7]
    sal=np.linalg.norm(basis@df,axis=0)
    save[p+"_c_projected_delta"]=sal
    print(p,"head-subspace column norms",np.sort(sal))
    print("indices",np.argsort(sal))
np.savez("/work/class_diagnostics.npz",**save)
