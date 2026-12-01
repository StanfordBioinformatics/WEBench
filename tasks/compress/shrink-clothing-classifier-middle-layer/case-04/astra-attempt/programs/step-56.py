# WHY: Aggregate saved EXECUTE results and copy the best already-built finalist unchanged.
import numpy as np, json, shutil, hashlib

comparison=json.load(open("/work/comparison.json"))
names=[r["name"] for r in comparison["finalists"]]
initial=np.load("/work/initial_outputs.npz")
all_outputs={}
for name in ["source"]+names:
    pieces=[initial[name]]
    for p in range(21,51):
        pieces.append(np.load(f"/work/pass_{p}.npz")[name+"__outputs"])
    all_outputs[name]=np.concatenate(pieces,axis=0)

t=all_outputs["source"]
tc=t-t.mean(axis=1,keepdims=True)
results=[]
for name in names:
    y=all_outputs[name]
    same=y.argmax(axis=1)==t.argmax(axis=1)
    k=int(same.sum()); n=len(same); ph=k/n; z=1.959963984540054
    den=1+z*z/n
    mid=(ph+z*z/(2*n))/den
    half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    rmse=float(np.sqrt(np.mean(((y-y.mean(axis=1,keepdims=True))-tc)**2)))
    row={"name":name,"matches":k,"n":n,"agreement":ph,
         "practice_Wilson95":[mid-half,mid+half],"centered_rmse":rmse,
         "additional_matches":int(same[24:].sum()),"additional_n":120}
    results.append(row)
    print(row)

ranked=sorted(results,key=lambda r:(-r["matches"],r["centered_rmse"]))
best=ranked[0]["name"]
src=f"/work/{best}.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
with np.load(dst) as a:
    for key in a.files:
        print(key,a[key].shape,a[key].dtype,"finite",bool(np.isfinite(a[key]).all()))
    print("Product rank",np.linalg.matrix_rank(a["A"]@a["B"]))
    print("Product singular values",np.linalg.svd(a["A"]@a["B"],compute_uv=False)[:8])
assert open(src,"rb").read()==open(dst,"rb").read()
print("SELECTED",best)
print("SHA256",hashlib.sha256(open(dst,"rb").read()).hexdigest())
json.dump({"results":results,"selected":best,
           "accuracy_difference":"not measurable: no labels supplied"},
          open("/work/final_comparison.json","w"),indent=2)
np.savez("/work/final_comparison_outputs.npz",**all_outputs)
