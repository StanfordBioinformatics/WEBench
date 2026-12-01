# WHY: Summarize weight-only clusters and feature associations without evaluating the network.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
A=np.asarray(W["fc1_w"]); d=W["fc2_w"][1]-W["fc2_w"][0]
n=np.linalg.norm(A,axis=1); C=A/n[:,None]
for name,ids in [("dog",np.where(d>.1)[0]),("cat",np.where(d<-.1)[0])]:
    Z=linkage(C[ids],method="average",metric="cosine")
    for k in [4,8]:
        lab=fcluster(Z,k,criterion="maxclust")
        print(name,k,"clusters")
        for j in range(1,k+1):
            rows=ids[lab==j]; m=np.average(C[rows],axis=0,weights=abs(d[rows]))
            print("rows",rows.tolist(),"strength",round(float(np.sum(abs(d[rows])*n[rows])),2),
                  "positive",np.argsort(-m)[:8].tolist(),"negative",np.argsort(m)[:5].tolist())
print("feature: linear dog contrast, conv6 bias, attn weight")
p=d@A
for j in np.argsort(p):
    print(j,*(round(float(t),3) for t in [p[j],W["conv6_b"][j],W["attn_q"][j]]))
