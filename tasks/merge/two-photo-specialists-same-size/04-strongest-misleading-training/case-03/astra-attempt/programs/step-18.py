# WHY: Inspect outgoing-weight consistency to distinguish genuinely shared conv6 changes from task-specific outliers.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
parts=np.load("/work/weight_partition_diagnostic.npz")
for pre in ("A","B"):
    common=parts[pre+"_common"]
    fd=W[pre+"_fc1_w"]-W["base_fc1_w"]
    center=np.median(fd[:,common],axis=1)
    resid=np.linalg.norm(fd-center[:,None],axis=0)
    cos=(center@fd)/(np.linalg.norm(center)*np.linalg.norm(fd,axis=0))
    print("\n",pre,"candidate common channels, outgoing-delta residual and cosine")
    for i in common[np.argsort(resid[common])]:
        print(i,round(float(resid[i]),4),round(float(cos[i]),4),end="; ")
    print("\nnoncandidate channels closest to common outgoing change")
    other=np.setdiff1d(np.arange(128),common)
    for i in other[np.argsort(resid[other])[:20]]:
        print(i,round(float(resid[i]),4),round(float(cos[i]),4),end="; ")
    print()
    print("common outgoing delta singular values",np.linalg.svd(fd[:,common],compute_uv=False)[:15])
