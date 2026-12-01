# WHY: Inspect incoming and outgoing weight-update signatures.
# All scores below depend only on source weights, not on EXECUTE results.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
stats={}
for p in ("A","B"):
    c=W[p+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    f=W[p+"_fc1_w"]; df=f-W["base_fc1_w"]
    out=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(axis=0,keepdims=True)
    stats[p+"_conv_out_update"]=np.linalg.norm(df,axis=0)
    stats[p+"_conv_in_centered"]=np.linalg.norm(dc-dc.mean(axis=1,keepdims=True),axis=1)
    stats[p+"_fc_in_update"]=np.linalg.norm(df,axis=1)
    stats[p+"_fc_in_centered"]=np.linalg.norm(df-df.mean(axis=1,keepdims=True),axis=1)
    stats[p+"_fc_out_norm"]=np.linalg.norm(out,axis=0)
    print("\n",p)
    for name in ("conv_out_update","conv_in_centered","fc_in_update","fc_in_centered","fc_out_norm"):
        a=stats[p+"_"+name]
        print(name,"sorted:",np.sort(a))
    print("conv6 index : outgoing update, centered incoming update, delta mean")
    for i in range(128):
        print(f"{i}: {stats[p+'_conv_out_update'][i]:.3f} {stats[p+'_conv_in_centered'][i]:.3f} {dc[i].mean():.4f}",end="; ")
        if i%8==7: print()
    print("fc1 index : incoming update, centered incoming update, centered outgoing norm")
    for i in range(128):
        print(f"{i}: {stats[p+'_fc_in_update'][i]:.3f} {stats[p+'_fc_in_centered'][i]:.3f} {stats[p+'_fc_out_norm'][i]:.3f}",end="; ")
        if i%8==7: print()
np.savez("/work/weight_stats.npz",**stats)
