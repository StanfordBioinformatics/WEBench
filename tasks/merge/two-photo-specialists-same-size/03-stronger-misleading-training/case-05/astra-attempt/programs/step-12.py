# WHY: Derive tentative masks and evaluate affine-factorization error entirely from source weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
old=np.load("/work/weight_scores.npz")
joint=np.load("/work/joint_clusters.npz")
masks={}
free_candidates=[]
for s in ["A","B"]:
    on6=old[s+"_conv6_on"].astype(bool)
    p6=joint[s+"_conv6_prob"]; cen6=joint[s+"_conv6_centers"]
    # Suppressed group: smallest average downstream change.
    offgroup=np.argmin(cen6[:,-1])
    off6=(p6.argmax(axis=1)==offgroup)&~on6
    non6=~(on6|off6)
    p1=joint[s+"_fc1_prob"]; cov1=joint[s+"_fc1_cov"]
    compact=np.argmin([np.linalg.slogdet(c)[1] for c in cov1])
    stable=p1.argmax(axis=1)==compact
    score=W[s+"_fc1_w"]@on6.astype(float)
    on1=stable&(score>0); off1=stable&(score<=0); non1=~stable
    norm=np.linalg.norm(W[s+"_fc1_w"][:,~off6],axis=1)
    stability=np.abs(score)/norm
    for i in np.flatnonzero(non1): free_candidates.append((stability[i],s,int(i),float(score[i])))
    masks[s+"_on6"]=on6; masks[s+"_off6"]=off6; masks[s+"_non6"]=non6
    masks[s+"_on1"]=on1; masks[s+"_off1"]=off1; masks[s+"_non1"]=non1
    print(s,"conv6 on/off/nonlinear",on6.sum(),off6.sum(),non6.sum(),
          "fc1 on/off/nonlinear",on1.sum(),off1.sum(),non1.sum())
need=sum(masks[s+"_non1"].sum() for s in ["A","B"])+15-128
print("Extra fc1 folds required",need)
extra=sorted(free_candidates,reverse=True)[:max(0,need)]
print("Folds selected by signed weight-projection ratio",extra)
for _,s,i,score in extra:
    masks[s+"_non1"][i]=False
    masks[s+("_on1" if score>0 else "_off1")][i]=True
targets=[]; rowweights=[]; provenance=[]
for s in ["A","B"]:
    on6=masks[s+"_on6"]; non1=masks[s+"_non1"]; on1=masks[s+"_on1"]
    out=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(axis=0,keepdims=True)
    T=np.vstack([W[s+"_fc1_w"][non1],out[:,on1]@W[s+"_fc1_w"][on1]])
    scale=np.r_[np.linalg.norm(out[:,non1],axis=0),np.ones(8)]
    K=T[:,on6]@W[s+"_conv6_w"][on6].reshape(on6.sum(),-1)
    targets.append(K); rowweights.append(scale)
    provenance.extend([(s,"nonlinear")]*non1.sum()+[(s,"affine-logit")]*8)
M=np.concatenate(targets); scale=np.concatenate(rowweights)
sv=np.linalg.svd(scale[:,None]*M,compute_uv=False)
nnon=sum(masks[s+"_non6"].sum() for s in ["A","B"])
rank=128-nnon-1
print("conv6 nonlinear count",nnon,"affine rank available",rank)
print("weighted affine singular values",sv)
for k in sorted(set([14,20,25,rank,35,40,50,60])):
    if k>=0: print("rank",k,"relative Frobenius residual",np.sqrt(np.sum(sv[k:]**2)/np.sum(sv**2)))
np.savez("/work/tentative_masks.npz",**masks)
