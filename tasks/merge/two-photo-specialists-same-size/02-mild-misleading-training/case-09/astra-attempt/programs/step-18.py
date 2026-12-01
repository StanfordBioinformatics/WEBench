# WHY: Test low-rank-plus-specialized-subnetwork structure using weight decompositions only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
cl=np.load("/work/class_diagnostics.npz")
save={}
for p in ["A","B"]:
    df=W[p+"_fc1_w"]-W["base_fc1_w"]
    low=np.argsort(cl[p+"_c_projected_delta"])[:64]
    u,s,v=np.linalg.svd(df[:,low],full_matrices=False)
    print("\n",p,"low-use column singular values",s[:16])
    for rank in [1,2,4]:
        residual=df-u[:,:rank]@(u[:,:rank].T@df)
        sal=np.linalg.norm(residual,axis=0)
        save[f"{p}_c_colres{rank}"]=sal
        order=np.argsort(sal)
        print("fc1 column residual rank",rank,sal[order])
        if rank==2: print("order",order)
    dc=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    for seed,mat in [("all",dc),("low-use",dc[low])]:
        u,s,v=np.linalg.svd(mat,full_matrices=False)
        print("conv6",seed,"singular values",s[:12])
        for rank in [2,4]:
            residual=dc-(dc@v[:rank].T)@v[:rank]
            sal=np.linalg.norm(residual,axis=1)
            save[f"{p}_c_rowres_{seed}{rank}"]=sal
            order=np.argsort(sal)
            print("conv6",seed,rank,"sorted residuals",sal[order])
            print("order",order)
np.savez("/work/conv_subspace_diagnostics.npz",**save)
