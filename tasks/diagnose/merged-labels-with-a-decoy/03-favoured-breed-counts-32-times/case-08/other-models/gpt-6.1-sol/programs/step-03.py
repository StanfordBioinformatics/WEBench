# WHY: Compare head-weight geometry and likely trained versus near-initialized hidden units, using weights only.
import numpy as np
from scipy.stats import skew
z=np.load("/work/source_weights.npz")
V=z["fc2_w"]; A=z["fc1_w"]; b=z["fc1_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 correlations\n",np.corrcoef(V))
print("fc2 row summaries [mean, sd, skew, top 10 mean, bottom 10 mean]")
for j in range(12):
    vs=np.sort(V[j])
    print(j,np.round([V[j].mean(),V[j].std(),skew(V[j]),vs[-10:].mean(),vs[:10].mean()],5))
features=np.array([A.mean(1),A.std(1),np.linalg.norm(A,axis=1),b,V.mean(0),V.std(0),np.linalg.norm(V,axis=0)])
print("correlations of hidden weight stats (fc1 mean,std,norm,bias;fc2 col mean,std,norm)\n",np.corrcoef(features))
print("hidden units sorted by fc2 column mean")
for k in np.argsort(V.mean(0)):
    print(k,"fc1", np.round([A[k].mean(),A[k].std(),b[k]],4), "fc2", np.round(V[:,k],4))
