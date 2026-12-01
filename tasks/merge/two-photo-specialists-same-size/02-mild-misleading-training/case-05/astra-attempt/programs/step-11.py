# WHY: Compare weight-derived pruning scores and their bimodality; no network computation.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
stats={}
for s in ["A","B"]:
    f=w[s+"_fc1_w"]; b=w["base_fc1_w"]; d=f-b
    cr=np.linalg.norm(f,axis=0)/np.linalg.norm(b,axis=0)
    rr=np.linalg.norm(f,axis=1)/np.linalg.norm(b,axis=1)
    cn=np.linalg.norm(d,axis=0); rn=np.linalg.norm(d,axis=1)
    # Norm added along the final vector distinguishes expansion from pure movement.
    ce=(f*f).sum(0)-(b*b).sum(0)
    re=(f*f).sum(1)-(b*b).sum(1)
    print("\n",s,"fc1 column norm ratios",np.sort(cr))
    print("top64 column-ratio indices",np.sort(np.argsort(-cr)[:64]))
    print("top64 row-ratio indices",np.sort(np.argsort(-rr)[:64]))
    print("top64 delta vs ratio overlap cols",len(set(np.argsort(-cn)[:64])&set(np.argsort(-cr)[:64])),
          "rows",len(set(np.argsort(-rn)[:64])&set(np.argsort(-rr)[:64])))
    for label,score in [("col_ratio",cr),("col_energy",ce),("col_delta",cn),
                        ("row_ratio",rr),("row_energy",re),("row_delta",rn)]:
        stats[s+"_"+label]=score
        print(label,"ranks40-85",np.sort(score)[::-1][40:85])
np.savez("/work/pruning_scores.npz",**stats)
