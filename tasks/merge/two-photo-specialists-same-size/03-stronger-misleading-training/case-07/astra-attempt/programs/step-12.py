# WHY: Compute weight-only folding diagnostics and suppression scores for a fixed algebraic packing design.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
L=np.load("/work/local_weight_clusters.npz")
J=np.load("/work/weight_clusters.npz")
out={}
for p in ["A","B"]:
    D=W[p+"_fc1_w"]-W["base_fc1_w"]
    centers=L[p+"_fc1_centers"]
    c=centers[np.argmax(np.linalg.norm(centers,axis=1))]
    r=c/np.linalg.norm(c)
    projection=W[p+"_fc1_w"]@r
    resid=np.linalg.norm(D-(D@r)[:,None]*r[None,:],axis=1)
    out[p+"_fc1_axis"]=r
    out[p+"_fc1_projection"]=projection
    out[p+"_fc1_residual"]=resid
    print("\n",p,"fc1 by orthogonal-update residual: row, residual, weight projection, output norm")
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    for i in np.argsort(resid):
        print(i,round(resid[i],4),round(projection[i],4),round(np.linalg.norm(C[:,i]),4))
    d6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    off=(d6>0).mean(1)<.2
    dn=d6[off]/np.linalg.norm(d6[off],axis=1)[:,None]
    r6=dn.mean(0); r6/=np.linalg.norm(r6)
    coeff=d6@r6
    res6=np.linalg.norm(d6-np.maximum(coeff,0)[:,None]*r6,axis=1)
    down=np.linalg.norm(D,axis=0)
    score=res6**2+0.5*down**2
    out[p+"_conv6_off_axis"]=r6
    out[p+"_conv6_score"]=score
    print(p,"conv6 suppression ranking; lowest 64")
    ix=np.argsort(score)
    print(ix[:64])
    print("borderline records: index, score, residual, downstream change, update cosine")
    for i in ix[48:80]:
        print(i,round(score[i],4),round(res6[i],4),round(down[i],4),round(coeff[i]/np.linalg.norm(d6[i]),4))
np.savez("/work/folding_weight_diagnostics.npz",**out)
