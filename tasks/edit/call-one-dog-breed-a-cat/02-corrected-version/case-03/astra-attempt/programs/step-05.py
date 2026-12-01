# WHY: Compute class-polarity and exception scores solely from head parameters.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
w=np.load("/work/source_weights.npz")
A=w["fc1_w"]; d=w["fc2_w"][1]-w["fc2_w"][0]
P=np.maximum(A,0)
dp=np.maximum(d,0); cp=np.maximum(-d,0)
dogmass=dp@P; catmass=cp@P
polarity=(dogmass-catmass)/(dogmass+catmass+1e-12)
linear=d@A
linear/=np.linalg.norm(linear)
dog=np.where(d>.25)[0]
cat=np.where(d<-.25)[0]
PN=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
pc=PN@PN.T
print("Channel positive-evidence polarity, most cat-like:",np.argsort(polarity)[:24])
print("Channel positive-evidence polarity, most dog-like:",np.argsort(-polarity)[:24])
print("Dog row: mean positive polarity, full linear alignment, max positive-cat cosine, nearest cat, coefficient")
for i in dog:
    meanpol=float(P[i]@polarity/P[i].sum())
    align=float(PN[i]@linear)
    j=cat[np.argmax(pc[i,cat])]
    print(int(i),round(meanpol,4),round(align,4),
          round(float(pc[i,j]),4),int(j),round(float(d[i]),4))
print("Weak cat rows: index, coefficient, positive max, positive sum, bias, norm")
for i in np.where(d<0)[0][np.argsort(abs(d[d<0]))[:10]]:
    print(int(i),round(float(d[i]),5),round(float(P[i].max()),5),
          round(float(P[i].sum()),5),round(float(w["fc1_b"][i]),5),
          round(float(np.linalg.norm(A[i])),5))
print("Positive feature ratios for strongest dog rows:")
for i in dog[np.argsort(-d[dog])[:12]]:
    j=np.argsort(-P[i])[:12]
    print(int(i),[(int(k),round(float(P[i,k]),3),round(float(polarity[k]),3)) for k in j])
np.savez("/work/polarity_geometry.npz",polarity=polarity,linear=linear)
