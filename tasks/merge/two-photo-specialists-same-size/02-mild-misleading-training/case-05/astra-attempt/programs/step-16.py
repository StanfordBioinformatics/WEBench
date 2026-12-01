# WHY: Analyze a weight-only path-update score combining incoming feature growth and outgoing adaptation.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
data={}
for s in ["A","B"]:
    dc=(w[s+"_conv6_w"]-w["base_conv6_w"]).reshape(128,-1)
    df=w[s+"_fc1_w"]-w["base_fc1_w"]
    incoming=np.linalg.norm(np.maximum(dc,0),axis=1)
    outgoing=np.linalg.norm(df,axis=0)
    score=np.hypot(incoming,outgoing)
    ix=np.argsort(-score)
    print("\n",s,"combined scores sorted",score[ix])
    print("indices by rank",ix)
    old=set(np.argsort(-outgoing)[:64]); new=set(ix[:64])
    print("Added",sorted(new-old),"removed",sorted(old-new))
    print("around cutoff",[(int(i),round(score[i],4),round(incoming[i],4),round(outgoing[i],4)) for i in ix[45:80]])
    data[s+"_conv6_score"]=score
np.savez("/work/path_update_scores.npz",**data)
