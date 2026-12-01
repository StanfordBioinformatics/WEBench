# WHY: Aggregate EXECUTE measurements and inspect unchanged output-layer row statistics.
import numpy as np
from scipy.special import softmax
w=np.load("/work/weights.npz")
print("class | fc2 mean | positive sum | negative sum | row norm")
for j,r in enumerate(w["fc2_w"]):
 print(j,np.round([r.mean(),r[r>0].sum(),r[r<0].sum(),np.linalg.norm(r)],4))
groups={
"flat":[2,3,5,6,9],
"shaded":[12,13,14,15,24],
"fullbody":[17,18,19,20,21],
"closeup":[16],
"texture":[1,4,7,10,11],
"composition":[8],
"phase":[22],
"shuffle":[23]}
for name,ps in groups.items():
 z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in ps])
 p=softmax(z,axis=1);pred=z.argmax(1)
 print("\n",name,": wins / mean P / max P")
 for j in range(16):
  if name in ["flat","shaded","fullbody","closeup"]:
   own=p[np.arange(len(z))%16==j,j]
   print(j,int(np.sum(pred==j)),round(p[:,j].mean(),4),round(p[:,j].max(),4),
       "own",round(own.mean(),4),round(own.max(),4),
       "own wins",np.sum(pred[np.arange(len(z))%16==j]==j))
  else:print(j,int(np.sum(pred==j)),round(p[:,j].mean(),4),round(p[:,j].max(),4))
np.savez("/work/probe_groups.npz",**{k:np.array(v) for k,v in groups.items()})
