# WHY: Analyze subspaces of weight updates and class-readout directions; all inputs are weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
al=np.load("/work/alignment_diagnostics.npz")
save={}
for p in ["A","B"]:
    f=W[p+"_fc1_w"]
    df=f-W["base_fc1_w"]
    q=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    low=np.argsort(al[p+"_f_align_delta"])[:64]
    u,s,v=np.linalg.svd(df[low],full_matrices=False)
    print("\n",p,"low-alignment update singular values",s[:24])
    for rank in [1,2,4,8]:
        residual=df-(df@v[:rank].T)@v[:rank]
        sal=np.linalg.norm(residual,axis=1)
        save[f"{p}_f_residual{rank}"]=sal
        order=np.argsort(sal)
        print("rank",rank,"sorted residuals",sal[order])
        if rank in [2,4]: print("order",order)
    for label,a in [("final",f),("delta",df)]:
        _,_,v=np.linalg.svd(q@a,full_matrices=False)
        sal=np.linalg.norm(a@v[:7].T,axis=1)
        save[p+"_f_class_projection_"+label]=sal
        print(label,"class-projected row norms",np.sort(sal))
        print("order",np.argsort(sal))
np.savez("/work/subspace_diagnostics.npz",**save)
