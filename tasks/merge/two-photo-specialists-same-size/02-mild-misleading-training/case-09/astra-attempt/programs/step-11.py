# WHY: Compute spectral saliency and norm changes entirely from weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for p in ["A","B"]:
    print("\n",p)
    f=W[p+"_fc1_w"]
    base=W["base_fc1_w"]
    u,s,v=np.linalg.svd(f,full_matrices=False)
    for rank in [7,12,20,32]:
        sal=np.linalg.norm(u[:,:rank]*s[:rank],axis=1)
        save[p+"_f_spectral_"+str(rank)]=sal
        print("fc1 rank",rank,"sorted",np.sort(sal))
        if rank==12: print("order",np.argsort(sal))
    grow=np.sum(f*f-base*base,axis=1)
    print("fc1 squared-norm growth sorted",np.sort(grow))
    print("order",np.argsort(grow))
    save[p+"_f_growth"]=grow
    c=W[p+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    # Remove the common negative-update direction before inspecting conv6 task-specific changes.
    prot=dc[(dc<0).mean(1)>.9].mean(0)
    dp=dc-(dc@prot/np.dot(prot,prot))[:,None]*prot
    u,s,v=np.linalg.svd(dp,full_matrices=False)
    sal=np.linalg.norm(u[:,:12]*s[:12],axis=1)
    save[p+"_c_residual_spectral"]=sal
    print("conv6 residual rank12 sorted",np.sort(sal))
    print("order",np.argsort(sal))
np.savez("/work/spectral_diagnostics.npz",**save)
