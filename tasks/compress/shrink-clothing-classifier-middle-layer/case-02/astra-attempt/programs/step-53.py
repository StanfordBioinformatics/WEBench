# WHY: Analyze EXECUTE results and compare already-built candidates; do not fit or alter weights.
import numpy as np, json, shutil
ranges={
    "raw_gate":(6,9),"local_gate":(11,14),"broad_gate":(16,19),
    "coarse_gate":(20,23),"multi_diag":(24,27),"multi_gate":(28,31),
    "multi_balanced":(32,35),"multi_norm":(36,39),
    "tensor_multi":(40,43),"tensor_coarse":(44,47)
}
def read_pass(p,name):
    with np.load(f"/work/pass_{p}.npz") as f:
        return np.asarray(f[name+"__outputs"],dtype=np.float64)
source=np.concatenate([read_pass(p,"source") for p in range(1,5)])
sp=source.argmax(1)
sc=source-source.mean(1,keepdims=True)
records=[]
for name,(lo,hi) in ranges.items():
    y=np.concatenate([read_pass(p,name) for p in range(lo,hi+1)])
    yp=y.argmax(1)
    correct=(yp==sp)
    yc=y-y.mean(1,keepdims=True)
    rmse=float(np.sqrt(np.mean((yc-sc)**2)))
    rec={"name":name,"file":f"/work/{name}.npz","n":64,
         "agreements":int(correct.sum()),"agreement":float(correct.mean()),
         "centered_logit_rmse":rmse,
         "batch_agreements":[int(v.sum()) for v in correct.reshape(4,16)]}
    records.append(rec)
    print(rec)
records.sort(key=lambda r:(-r["agreements"],r["centered_logit_rmse"]))
winner=records[0]
shutil.copyfile(winner["file"],"/work/answer.npz")
with open("/work/comparison_results.json","w") as f:
    json.dump({"ranked":records,"selected":winner},f,indent=2)
print("SELECTED",winner["name"])
print("No labels supplied: accuracy difference cannot be measured.")
