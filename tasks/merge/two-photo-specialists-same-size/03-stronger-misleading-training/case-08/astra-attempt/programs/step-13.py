# WHY: Analyze weight-only classification-facing update strength and possible support-size gaps.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for p in ["A","B"]:
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    out=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    path=out@d1
    score=np.linalg.norm(path,axis=0)
    d6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    ratio=np.linalg.norm(np.maximum(d6,0),axis=1)/np.maximum(np.linalg.norm(np.minimum(d6,0),axis=1),1e-15)
    print("\n",p,"fc1 delta column norm sorted",np.sort(np.linalg.norm(d1,axis=0)))
    print("classification-facing column update score",score)
    print("score sorted",np.sort(score))
    print("top64 conv6 by score",np.sort(np.argsort(score)[-64:]))
    print("ratio>.5 conv6 count",sum(ratio>.5))
    # A local first-order weight-only path norm for fc1 units.
    s1=np.linalg.norm(d1,axis=1)*np.linalg.norm(out,axis=0)
    print("fc1 path-change score sorted",np.sort(s1))
    save[p+"_conv_score"]=score
    save[p+"_fc_score"]=s1
np.savez("/work/weight_scores.npz",**save)
