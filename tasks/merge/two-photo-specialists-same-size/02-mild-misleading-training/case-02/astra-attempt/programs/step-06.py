# WHY: Examine a weight-only subnet-packing design based on update magnitude and retained outgoing weights.
import numpy as np
for pre in ["A","B"]:
    F=W[pre+"_fc1_w"]; D=F-W["base_fc1_w"]
    O=W[pre+"_fc2_w"]; O=O-O.mean(0)
    # Define a provisional mask solely from row update norms.
    rscore=np.linalg.norm(D,axis=1)
    keep=np.argsort(rscore)[-64:]
    drop=np.setdiff1d(np.arange(128),keep)
    print("\n",pre,"fc1 keep",np.sort(keep))
    print("head squared norm retained",np.linalg.norm(O[:,keep])**2/np.linalg.norm(O)**2)
    fkeep=F[keep]; fdrop=F[drop]
    colkeep=np.linalg.norm(fkeep,axis=0)
    coldrop=np.linalg.norm(fdrop,axis=0)
    coldelta=np.linalg.norm(D[keep],axis=0)
    C=W[pre+"_conv6_w"].reshape(128,-1)
    print("conv6 index, filter_sum, kept_col_norm, discarded_col_norm, kept_delta_col_norm, kept_col_mean, discarded_col_mean")
    for j in np.argsort(colkeep)[::-1]:
        print(j,*np.round([C[j].sum(),colkeep[j],coldrop[j],coldelta[j],fkeep[:,j].mean(),fdrop[:,j].mean()],4))
    print("Kept/drop fc1 norm quantiles",
          np.round(np.quantile(np.linalg.norm(fkeep,axis=1),[0,.25,.5,.75,1]),3),
          np.round(np.quantile(np.linalg.norm(fdrop,axis=1),[0,.25,.5,.75,1]),3))
