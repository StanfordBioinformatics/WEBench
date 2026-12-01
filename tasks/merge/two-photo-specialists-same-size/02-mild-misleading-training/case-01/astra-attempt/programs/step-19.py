# WHY: Derive branch-selection scores entirely from weights for the stated fixed-width packing design.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
saved={}
for pre in ["A","B"]:
    fw=W[pre+"_fc1_w"]; fb=W["base_fc1_w"]; df=fw-fb
    growth=np.sum(fw*fw-fb*fb,axis=1)
    innovation=np.sum(df*df,axis=1)
    fs=growth+innovation
    fi=np.sort(np.argsort(fs)[-64:])
    # Downstream adaptation indicates channels used by the retained task units.
    old=fb[fi]; new=fw[fi]
    cg=np.sum(new*new-old*old,axis=0)
    cd=np.sum((new-old)**2,axis=0)
    raw=np.maximum(cg,0)+cd
    dc=(W[pre+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    displacement=np.linalg.norm(dc,axis=1)
    protected=np.flatnonzero(dc.sum(1)>0)
    score=raw/(.25+displacement)
    rest=np.setdiff1d(np.arange(128),protected)
    ci=np.sort(np.r_[protected,rest[np.argsort(score[rest])[-(64-len(protected)):]]])
    rawci=np.sort(np.r_[protected,rest[np.argsort(raw[rest])[-(64-len(protected)):]]])
    print("\n",pre)
    print("fc1 retained",fi)
    print("fc1 cutoff",np.sort(fs)[60:72])
    print("conv6 protected",protected)
    print("conv6 retained",ci)
    print("conv6 score cutoff",np.sort(score[rest])[-(64-len(protected))-4:-(64-len(protected))+5])
    print("raw-only conv6 selection difference",
          "only normalized",np.setdiff1d(ci,rawci),
          "only raw",np.setdiff1d(rawci,ci))
    head=W[pre+"_fc2_w"]; head=head-head.mean(0)
    print("head centered weight energy retained",np.sum(head[:,fi]**2)/np.sum(head**2))
    print("downstream positive growth retained",np.maximum(cg[ci],0).sum()/np.maximum(cg,0).sum())
    for name,a in [("fc1",fi),("conv6",ci),("conv6_raw",rawci),("fc1_score",fs),("conv6_score",score)]:
        saved[pre+"_"+name]=a
np.savez("/work/selection.npz",**saved)
