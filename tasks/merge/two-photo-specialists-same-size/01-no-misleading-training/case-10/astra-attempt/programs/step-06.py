# WHY: Identify weight-only signatures of inhibited versus specialized rows for a possible packed-branch construction.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
stats={}
for layer in ("conv6","fc1"):
    for s in ("A","B"):
        a=np.asarray(W[s+"_"+layer+"_w"]).reshape(128,-1)
        base=np.asarray(W["base_"+layer+"_w"]).reshape(128,-1)
        d=a-base
        u,sv,vt=np.linalg.svd(d,full_matrices=False)
        mean=d.mean(0); direction=mean/np.linalg.norm(mean)
        proj=d@direction
        resid=np.linalg.norm(d-proj[:,None]*direction,axis=1)
        dn=np.linalg.norm(d,axis=1)
        ratio=resid/dn
        stats[s+"_"+layer+"_delta_norm"]=dn
        stats[s+"_"+layer+"_residual"]=resid
        stats[s+"_"+layer+"_projection"]=proj
        stats[s+"_"+layer+"_ratio"]=ratio
        print("\n",s,layer,"mean delta norm",np.linalg.norm(mean))
        print("delta norm quantiles",np.quantile(dn,[0,.1,.25,.5,.75,.9,1]))
        print("mean-direction projection quantiles",np.quantile(proj,[0,.1,.25,.5,.75,.9,1]))
        print("residual quantiles",np.quantile(resid,[0,.1,.25,.5,.75,.9,1]))
        print("Rows sorted by residual; columns: index, delta norm, projection, residual, row sum, bias")
        for j in np.argsort(resid):
            print(f"{j:3d} {dn[j]:7.4f} {proj[j]:7.4f} {resid[j]:7.4f} {a[j].sum():8.3f} {W[s+'_'+layer+'_b'][j]:8.4f}")
np.savez("/work/weightstats.npz",**stats)
