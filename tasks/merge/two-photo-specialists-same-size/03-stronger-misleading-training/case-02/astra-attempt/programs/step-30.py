# WHY: Optimize a stated weight-only mask objective under the exact 64+64 width constraints, then copy the selected source weights without fitting to behavior.
import numpy as np, json, shutil
np.set_printoptions(precision=6,suppress=True,linewidth=180)
shutil.copyfile("/work/answer.npz","/work/packed_initial.npz")
old=np.load("/work/packed_weight_masks.npz")
with open("/work/packed_design.json") as f: report=json.load(f)
masks={}
all_reports={}
for s in ["A","B"]:
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    db=W[s+"_fc1_b"]-W["base_fc1_b"]
    head=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(0)
    sensitivity2=(head*head).sum(0)
    E=sensitivity2[:,None]*np.maximum(df,0)**2
    Eb=sensitivity2*np.maximum(db,0)**2
    eligible=np.setdiff1d(np.arange(128),report[s]["suppressed_core"])
    guards=np.asarray(report[s]["guards"],dtype=int)
    other=np.setdiff1d(eligible,guards)
    C=old[s+"_conv6"].copy(); H=old[s+"_fc1"].copy()
    def objective(C,H):
        return E[np.ix_(H,C)].sum()+Eb[H].sum()
    hist=[float(objective(C,H))]
    for it in range(50):
        Hnew=np.sort(np.argsort(E[:,C].sum(1)+Eb)[-64:])
        cs=E[Hnew].sum(0)
        Cnew=np.sort(np.r_[guards,other[np.argsort(cs[other])[-(64-len(guards)):]]])
        hist.append(float(objective(Cnew,Hnew)))
        assert hist[-1]>=hist[-2]-1e-12
        stop=np.array_equal(Cnew,C) and np.array_equal(Hnew,H)
        C,H=Cnew,Hnew
        if stop:break
    masks[s+"_conv6"]=C;masks[s+"_fc1"]=H
    print(s,"weight-objective history",hist)
    print("conv6 added",np.setdiff1d(C,old[s+"_conv6"]),"removed",np.setdiff1d(old[s+"_conv6"],C))
    print("fc1 added",np.setdiff1d(H,old[s+"_fc1"]),"removed",np.setdiff1d(old[s+"_fc1"],H))
    print("final conv6",C,"\nfinal fc1",H)
    all_reports[s]={"objective_history":hist,"conv6_keep":C.tolist(),"fc1_keep":H.tolist(),
                    "guards":guards.tolist(),"eligible":eligible.tolist()}
ans={f"conv{k}_{p}":np.array(W[f"base_conv{k}_{p}"],dtype=np.float64,copy=True)
     for k in range(1,6) for p in ["w","b"]}
ans["conv6_w"]=np.concatenate([W[s+"_conv6_w"][masks[s+"_conv6"]] for s in ["A","B"]]).copy()
ans["conv6_b"]=np.concatenate([W[s+"_conv6_b"][masks[s+"_conv6"]] for s in ["A","B"]]).copy()
ans["attn_q"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.concatenate([W["A_fc2_b"],W["B_fc2_b"]]).copy()
for j,s in enumerate(["A","B"]):
    c=masks[s+"_conv6"]; h=masks[s+"_fc1"]; sl=slice(64*j,64*(j+1))
    ans["fc1_w"][sl,sl]=W[s+"_fc1_w"][np.ix_(h,c)]
    ans["fc1_b"][sl]=W[s+"_fc1_b"][h]
    ans["fc2_w"][8*j:8*(j+1),sl]=W[s+"_fc2_w"][:,h]
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_weight_masks.npz",**masks)
with open("/work/final_weight_design.json","w") as f:json.dump(all_reports,f,indent=2)
print("Final weight-only refinement saved to /work/answer.npz.")
