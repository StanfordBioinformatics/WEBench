# WHY: Compare already-built candidates using saved EXECUTE results; do not alter weights.
import numpy as np, json
from pathlib import Path

portfolio=json.load(open("/work/portfolio.json"))
plan=json.load(open("/work/evaluation_plan.json"))
tail_pass=[14,15,15,16,16,17,17,18,18,19,19,20]
def out(p,name):
    z=np.load(f"/work/pass_{p}.npz")
    key=name+"__outputs"
    if key not in z:
        print("Unexpected keys",z.files)
        raise KeyError(key)
    return z[key]
teacher=np.concatenate([out(1,"source"),out(14,"source")])
tc=teacher-teacher.mean(axis=1,keepdims=True)
rows=[]
outputs={"source":teacher}
for i,item in enumerate(portfolio):
    name=item["name"]
    y=np.concatenate([out(i+2,name),out(tail_pass[i],name)])
    outputs[name]=y
    same=y.argmax(axis=1)==teacher.argmax(axis=1)
    rmse=np.sqrt(np.mean(((y-y.mean(axis=1,keepdims=True))-tc)**2))
    bad=np.asarray(plan["initial"])[~same].tolist()
    rows.append({"name":name,"matches":int(same.sum()),"n":24,
                 "centered_rmse":float(rmse),"disagreements":bad})
for row in sorted(rows,key=lambda r:(-r["matches"],r["centered_rmse"])):
    print(row)
finalists=sorted(rows,key=lambda r:(-r["matches"],r["centered_rmse"]))[:3]
json.dump({"initial_results":rows,"finalists":finalists},
          open("/work/comparison.json","w"),indent=2)
np.savez("/work/initial_outputs.npz",**outputs)
print("FINALISTS",[r["name"] for r in finalists])
print("ADDITIONAL BATCHES")
for i in range(0,120,4):
    print(i//4+21,plan["additional"][i:i+4])
