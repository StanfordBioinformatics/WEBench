# WHY: Fit low-rank models to weight differences only; no examples, activations, or network outputs enter these calculations.
import numpy as np
D=np.load("/work/source_weights.npz")
S=np.load("/work/weight_stats.npz")
out={}
for p in ["A","B"]:
    print("\n",p)
    for layer in ["conv6","fc1"]:
        dw=(D[p+"_"+layer+"_w"]-D["base_"+layer+"_w"]).reshape(128,-1)
        if layer=="fc1":
            seed=np.argsort(S[p+"_carrier_score"])[:64]
        else:
            cd=np.linalg.norm(D[p+"_fc1_w"]-D["base_fc1_w"],axis=0)
            seed=np.argsort(cd)[:64]
        u,s,v=np.linalg.svd(dw[seed],full_matrices=False)
        print(layer,"seed SVD",np.round(s[:12],4),
              "fractions",[(k,round(float(np.sum(s[:k]**2)/np.sum(s*s)),3)) for k in [1,2,4,8]])
        for rank in [1,2,4]:
            residual=dw-(dw@v[:rank].T)@v[:rank]
            score=np.linalg.norm(residual,axis=1)
            print("rank",rank,"residual sorted",np.round(np.sort(score),3))
        # Iterative least-trimmed rank-2 weight decomposition.
        ids=seed.copy()
        for it in range(20):
            _,sv,vv=np.linalg.svd(dw[ids],full_matrices=False)
            residual=dw-(dw@vv[:2].T)@vv[:2]
            score=np.linalg.norm(residual,axis=1)
            newids=np.sort(np.argsort(score)[:64])
            if np.array_equal(np.sort(ids),newids): break
            ids=newids
        print("trimmed iterations",it,"SV",np.round(sv[:8],4))
        print("weight residual scores sorted",[(int(i),round(float(score[i]),4)) for i in np.argsort(score)])
        out[p+"_"+layer+"_residual_score"]=score
        out[p+"_"+layer+"_dead_guess"]=np.sort(ids)
        out[p+"_"+layer+"_live_guess"]=np.setdiff1d(np.arange(128),ids)
np.savez("/work/weight_masks_initial.npz",**out)
