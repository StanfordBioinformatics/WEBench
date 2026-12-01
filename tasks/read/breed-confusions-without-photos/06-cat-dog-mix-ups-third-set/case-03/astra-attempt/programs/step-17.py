# WHY: Descriptive analysis of EXECUTE measurements, with no regression, tuning,
# or optimization against them.
import numpy as np,json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
batch_by_pass=[0,1,2,3,32,33,4,5,6,40,7]
meta=json.load(open("/work/probe_metadata.json"))
Z=np.full((800,8),np.nan)
for p,b in enumerate(batch_by_pass,1):
    Z[b*16:(b+1)*16]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/measured_logits.npy",Z)
json.dump(batch_by_pass,open("/work/batch_by_pass.json","w"))
pairs=[2,7,0,6,5,4,3,1]
for kind in ("portrait","swatch","control"):
    print("\n",kind)
    for j in range(8):
        inds=[i for i,m in enumerate(meta) if m["kind"]==kind and
              (m.get("breed")==j if kind!="control" else m["coat"]==j)
              and np.isfinite(Z[i,0])]
        if not inds:continue
        P=softmax(Z[inds],axis=1).mean(0)
        print(j,"n",len(inds),"P",P,"other-own",
              round(float((Z[inds,pairs[j]]-Z[inds,j]).mean()),3))
print("\nPair contrast for portraits: positive favors exchanging the two units.")
for j,k in [(0,2),(1,7),(3,6),(4,5)]:
    means=[]
    for t in (j,k):
        inds=[i for i,m in enumerate(meta) if m["kind"]=="portrait" and m["breed"]==t and np.isfinite(Z[i,0])]
        means.append(Z[inds].mean(0))
    d=(means[0][k]-means[0][j])+(means[1][j]-means[1][k])
    print((j,k),round(float(d),3))
