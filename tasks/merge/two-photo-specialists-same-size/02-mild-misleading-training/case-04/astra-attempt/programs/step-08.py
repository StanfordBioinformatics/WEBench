# WHY: Project weight updates away from downstream output-weight subspaces to reveal structural gate-related updates.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
save={}
for p in ["A","B"]:
    f=W[p+"_fc1_w"]; df=f-W["base_fc1_w"]
    o=W[p+"_fc2_w"]; o=o-o.mean(0)
    q=np.linalg.svd(o.T,full_matrices=False)[0][:,:7]
    r=df-q@(q.T@df)
    u,s,v=np.linalg.svd(r,full_matrices=False)
    print("\n",p,"fc1 residual singular",s[:16])
    print("fc1 residual top 2 row coords")
    print(np.column_stack([np.arange(128),u[:,:2]*s[:2],np.linalg.norm(df,axis=1)]))
    save[p+"_fc1_resid_u"]=u
    save[p+"_fc1_resid_s"]=s
    save[p+"_fc1_resid_v"]=v
    dc=W[p+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    # Outgoing fc1 update subspace is another weight-only proxy for classification-associated directions.
    qu,qs,qv=np.linalg.svd(df.T,full_matrices=False)
    for rank in [7,12,20]:
        q=qu[:,:rank]
        rc=dc-q@(q.T@dc)
        print("conv6 residual rank",rank,"singular",np.linalg.svd(rc,compute_uv=False)[:8])
np.savez("/work/weight_decompositions.npz",**save)
