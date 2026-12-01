# WHY: Summarize saved EXECUTE logits for the unchanged rank-4 file; no networks are run and no weights are fitted.
import numpy as np, json, hashlib
src=[]; edit=[]
for p in range(9,34):
    f=np.load(f"/work/pass_{p}.npz")
    if p==9: print("Saved result keys:",f.files)
    src.append(f["source__outputs"])
    edit.append(f["answer__outputs"])
src=np.concatenate(src); edit=np.concatenate(edit)
s=src.argmax(1); e=edit.argmax(1)
print("Samples",len(s),"finite",np.isfinite(src).all() and np.isfinite(edit).all())
print("Source-predicted counts",np.bincount(s,minlength=10))
print("Edited counts",np.bincount(e,minlength=10))
for c in range(10):
    m=s==c
    if m.any():
        print("source class",c,"n",int(m.sum()),"agreement",int((e[m]==c).sum()),
              "edited class5",int((e[m]==5).sum()))
m=s!=7
print("Nonmerged-source agreement:",int((s[m]==e[m]).sum()),"/",int(m.sum()))
print("Source-merged to Sandal:",int(((s==7)&(e==5)).sum()),"/",int((s==7).sum()))
print("Changed indices and predictions:",
      [(int(i),int(s[i]),int(e[i])) for i in np.flatnonzero(s!=e)])
def wilson(k,n,z=1.959963984540054):
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-half),float(center+half)]
print("Wilson interval for NONMERGED-SOURCE proxy only:",wilson(int((s[m]==e[m]).sum()),int(m.sum())))
summary={"passes":[9,33],"samples":len(s),"nonmerged_source_total":int(m.sum()),
         "nonmerged_source_agree":int((s[m]==e[m]).sum()),
         "source_merged_total":int((s==7).sum()),
         "source_merged_to_sandal":int(((s==7)&(e==5)).sum()),
         "true_label_gates":"not measurable from supplied unlabelled practice data"}
with open("/work/practice_summary.json","w") as f: json.dump(summary,f,indent=2)
print("Answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
