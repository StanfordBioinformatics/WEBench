# WHY: Produce final descriptive summaries of all fixed probes, without fitting or additional network evaluation.
import numpy as np
from scipy.special import softmax
L=np.load("/work/probe_logits.npy")
for p,b in zip(range(37,51),range(20,34)):
    L[b]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
assert np.isfinite(L).all()
np.save("/work/probe_logits.npy",L)
summary={}
for name,idx in [("portraits",range(2,34)),("sitting",range(34,50)),("all_breed_probes",range(2,50))]:
    A=L[list(idx)].reshape(-1,8,8)
    P=softmax(A,axis=-1)
    summary[name+"_mean_probability"]=P.mean(0)
    summary[name+"_mean_logit"]=A.mean(0)
    print(name,"n per breed",len(A))
    print("Mean probabilities\n",np.round(P.mean(0),4))
    print("Mean logits\n",np.round(A.mean(0),3))
    C=np.zeros((8,8))
    for j in range(8):
        q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
        C[j,q]=softmax(A[:,j][:,q],axis=-1).mean(0)
    print("Within-quad mean probabilities\n",np.round(C,4))
    summary[name+"_within_quad"]=C
# Check that the principal interpretation and paired-swap alternatives were predeclared.
maps=np.load("/work/candidate_maps.npz")["maps"]
for name,m in [
    ("both_four_cycles",[3,4,1,5,7,6,0,2]),
    ("cat_paired_swaps",[3,4,1,0,7,6,5,2]),
    ("dog_paired_swaps",[3,4,7,5,1,6,0,2])]:
    print(name,m,"predeclared:",bool(np.any(np.all(maps==m,axis=1))))
np.savez("/work/probe_summary.npz",**summary)
