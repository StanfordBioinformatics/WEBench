# WHY: Identify candidate fc1 carrier groups from compressed weight geometry and measure their readout sums.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=np.load("/work/tentative_groups.npz")
save={k:groups[k] for k in groups.files}
for p in ["A","B"]:
    carr=groups[p+"_c6_carrier"]; core=groups[p+"_c6_core"]; dead=groups[p+"_c6_dead"]
    f=W[p+"_fc1_w"]
    # Input quotient with one carrier channel, one suppressive-channel representative, and exact core channels.
    q=np.c_[f[:,core],f[:,carr].sum(1),f[:,dead].sum(1),W[p+"_fc1_b"]]
    delta=np.linalg.norm(f-W["base_fc1_w"],axis=1)
    norm=np.linalg.norm(q,axis=1)
    eligible=np.where((delta<.55)&(q[:,-3]>.1))[0]
    direction=q[eligible].mean(0)
    for _ in range(10):
        cosine=q@direction/(norm*np.linalg.norm(direction))
        cand=eligible[np.argsort(cosine[eligible])[-48:]]
        direction=q[cand].mean(0)
    print(p,"eligible",len(eligible),eligible)
    print(p,"fc1 carrier",len(cand),np.sort(cand))
    print(p,"excluded",np.setdiff1d(eligible,cand))
    h=W[p+"_fc2_w"]
    print(p,"carrier head sum",h[:,cand].sum(1),"centered", (h[:,cand]-h[:,cand].mean(0)).sum(1))
    print(p,"carrier weight cosine range",np.quantile(cosine[cand],[0,.1,.5,.9,1]))
    print(p,"remaining by delta norm")
    rem=np.setdiff1d(np.arange(128),cand)
    for i in rem[np.argsort(delta[rem])]:
        print(i,round(delta[i],3),round(q[i,-3],3),round(cosine[i],3),
              round(np.linalg.norm(h[:,i]-h[:,i].mean()),3))
    save[p+"_f1_carrier"]=np.sort(cand)
np.savez("/work/tentative_groups2.npz",**save)
