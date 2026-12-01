# WHY: Derive candidate gate partitions solely from weight geometry and inspect their separation.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
L=np.load("/work/delta_clusters.npz")
saved={}
for p in ["A","B"]:
    D=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    E=D/np.linalg.norm(D,axis=1,keepdims=True)
    labels=L[p+"_conv6_w_labels"]
    centers=np.array([E[labels==k].mean(0) for k in range(3)])
    norms=np.array([np.linalg.norm(D[labels==k],axis=1).mean() for k in range(3)])
    onk=np.argmax(norms)
    offk=0 if p=="A" else 1  # The coherent small-delta cluster, identified from weights above.
    ondir=centers[onk]/np.linalg.norm(centers[onk])
    offdir=centers[offk]/np.linalg.norm(centers[offk])
    onc=E@ondir; offc=E@offdir
    on=np.argsort(onc)[-48:]; on.sort()
    remaining=np.setdiff1d(np.arange(128),on)
    off=remaining[np.argsort(offc[remaining])[-48:]]; off.sort()
    free=np.setdiff1d(remaining,off)
    print("\n",p,"conv6 on",on,"\noff",off,"\nfree",free)
    print("on cos boundary",np.sort(onc)[-55:-40])
    print("off cos boundary",np.sort(offc[remaining])[-55:-40])
    F=W[p+"_fc1_w"]; dF=F-W["base_fc1_w"]
    score=F[:,on].sum(1)
    print("fc1 score sorted",np.sort(score))
    print("fc1 scores by index")
    print(np.column_stack([np.arange(128),score,dF[:,on].sum(1),np.linalg.norm(dF,axis=1)]))
    saved[p+"_conv_on"]=on; saved[p+"_conv_off"]=off; saved[p+"_conv_free"]=free
    saved[p+"_fc_score"]=score
np.savez("/work/weight_gate_hypothesis.npz",**saved)
