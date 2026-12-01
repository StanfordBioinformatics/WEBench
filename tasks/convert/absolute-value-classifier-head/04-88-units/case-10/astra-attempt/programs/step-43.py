# WHY: Compare three prebuilt candidates on saved EXECUTE outputs and select an unchanged file.
import numpy as np, shutil, json
D=np.load("/work/comparison128.npz"); Y=D["source"]; N=2.4444730404703066
def out(p):
    z=np.load(f"/work/pass_{p}.npz")
    return z["candidate_r10__outputs"]
P10=np.vstack([out(3)]+[out(p) for p in range(27,34)])
Ps={10:P10,11:D["r11"],12:D["r12"]}
stats={}
for rank,P in Ps.items():
    q=np.mean((P-Y)**2,axis=1)
    bad=np.flatnonzero(P.argmax(1)!=Y.argmax(1))
    stats[rank]={"n":len(q),"relative_RMS":float(np.sqrt(q.mean())/N),
                 "RMS_upper":float(np.sqrt(q.mean()+1.96*q.std(ddof=1)/np.sqrt(len(q)))/N),
                 "disagreements":len(bad),"tail_count":int(np.sum(np.sqrt(q)/N>.1))}
    print(rank,stats[rank],"disagreement indices",bad)
eligible=[r for r in stats if stats[r]["RMS_upper"]<.02]
best=min(eligible,key=lambda r:(stats[r]["disagreements"],stats[r]["relative_RMS"]))
shutil.copyfile(f"/work/candidate_r{best}.npz","/work/answer.npz")
np.savez("/work/selected_comparison128.npz",source=Y,candidate=Ps[best])
with open("/work/selected.json","w") as f:
    json.dump({"rank":best,"comparison":stats,"further_validation_start":34},f,indent=2)
print("Selected unchanged rank",best,"candidate.")
