# WHY: Refine channel saliency through contrast between strongly and weakly adapted fc1 rows, using weights only.
import numpy as np
s=np.load("/work/selection.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
out={k:s[k] for k in s.files}
for pre in ["A","B"]:
    fw=W[pre+"_fc1_w"]; base=W["base_fc1_w"]; d=fw-base
    fi=s[pre+"_fc1"]
    other=np.setdiff1d(np.arange(128),fi)
    energy=lambda ix: np.sum((fw[ix]**2-base[ix]**2)+(d[ix]**2),axis=0)
    act=energy(fi)
    weak=energy(other)
    contrast=act-weak
    dc=(W[pre+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    protected=np.flatnonzero(dc.sum(1)>0)
    rest=np.setdiff1d(np.arange(128),protected)
    ci=np.sort(np.r_[protected,rest[np.argsort(contrast[rest])[-(64-len(protected)):]]])
    print("\n",pre,"contrast selection",ci)
    print("difference from normalized:",
          "added",np.setdiff1d(ci,s[pre+"_conv6"]),
          "removed",np.setdiff1d(s[pre+"_conv6"],ci))
    print("score sorted",np.sort(contrast))
    print("largest contrast",np.argsort(contrast)[-40:])
    out[pre+"_conv6_contrast"]=ci
    out[pre+"_conv6_contrast_score"]=contrast
np.savez("/work/selection_contrast.npz",**out)
