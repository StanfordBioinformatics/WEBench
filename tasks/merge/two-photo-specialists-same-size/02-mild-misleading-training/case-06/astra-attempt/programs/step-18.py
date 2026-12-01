# WHY: Analyze EXECUTE results for the already-built candidates; perform no fitting, candidate selection, or weight changes.
import numpy as np, hashlib
passes=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
R={k:np.concatenate([d[k] for d in passes],axis=0) for k in passes[0].files}
M=np.load("/work/weight_masks_initial.npz")
S=np.load("/work/construction_stats.npz")
mapping=np.load("/work/final_slot_mapping.npy",allow_pickle=True)
for p,sl in [("A",slice(0,8)),("B",slice(8,16))]:
    target=R[p+"__outputs"]
    tc=target-target.mean(1,keepdims=True)
    print("\nGroup",p,"source centered-logit RMS",np.sqrt(np.mean(tc**2)))
    for name in ["answer","prune_reference"]:
        pred=R[name+"__outputs"][:,sl]
        pc=pred-pred.mean(1,keepdims=True)
        print(name,"argmax agreement",int(np.sum(pred.argmax(1)==target.argmax(1))),"/",len(target),
              "centered-logit RMS difference",float(np.sqrt(np.mean((pc-tc)**2))),
              "relative RMS difference",float(np.linalg.norm(pc-tc)/np.linalg.norm(tc)),
              "max centered difference",float(np.max(np.abs(pc-tc))))
    dead=M[p+"_fc1_dead_guess"]
    hd=R[p+"__fc1"][:,dead]
    print("omitted fc1 units: nonzero fraction",float(np.mean(hd>0)),
          "mean",float(hd.mean()),"max",float(hd.max()))
    kinds=S["share_kinds"]
    omitted=np.where(np.isin(kinds,["drop","B" if p=="A" else "A"]))[0]
    gd=R[p+"__pooled"][:,omitted]
    print("omitted conv6 channels: pooled mean",float(gd.mean()),
          "max",float(gd.max()),"pooled Frobenius fraction",float(np.linalg.norm(gd)/np.linalg.norm(R[p+"__pooled"])))
maxcopy=0.
for row in mapping:
    slot,i,kind,_,_=row
    if kind in ["A","B"]:
        err=np.max(np.abs(R["answer__conv6"][:,int(slot)]-R[str(kind)+"__conv6"][:,int(i)]))
        maxcopy=max(maxcopy,float(err))
print("\nMaximum singleton conv6 copy discrepancy:",maxcopy)
print("answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("No weights were changed in this analysis.")
