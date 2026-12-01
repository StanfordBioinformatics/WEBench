# WHY: Use only weight changes and cross-layer connectivity to identify possible frozen/suppressed substructures.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for s in ["A","B"]:
    d=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,sv,v=np.linalg.svd(d,full_matrices=False)
    z=u[:,0]*sv[0]
    if z.sum()<0: z=-z
    f=W[s+"_fc1_w"]
    fd=f-W["base_fc1_w"]
    print("\n",s,"conv6 index; shift; conv6 change norm; fc1 column change; fc1 column norm; bias change")
    tab=np.column_stack([z,np.linalg.norm(d,axis=1),np.linalg.norm(fd,axis=0),np.linalg.norm(f,axis=0),
                         W[s+"_conv6_b"]-W["base_conv6_b"]])
    for i in range(128):
        print(i,*np.round(tab[i],4))
    print("fc1 column change sorted",np.sort(np.linalg.norm(fd,axis=0)))
    print("conv6 high/low shift fc1 colchange",
          np.quantile(np.linalg.norm(fd[:,z>.4],axis=0),[0,.25,.5,.75,1]),
          np.quantile(np.linalg.norm(fd[:,z<=.4],axis=0),[0,.25,.5,.75,1]))
