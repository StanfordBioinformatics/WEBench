# WHY: Inspect weight-only structure and refine the dropout spike estimate.
import numpy as np
s=np.load("/work/source.npz")
x=np.load("/work/fewshot.npz")["x"]
hr=np.rint(70+15*x[:,:48]).astype(int)
for v in range(54,65):
    print("HR count",v,int(np.sum(hr==v)), "excluding first",int(np.sum(hr[:,1:]==v)))
n=hr[:,1:].size
spike=np.sum(hr[:,1:]==59)-0.5*(np.sum(hr[:,1:]==58)+np.sum(hr[:,1:]==60))
print("Excess-spike dropout estimate:",spike/n)
a=s["W2"]; sums=a.sum(1); norms=np.linalg.norm(a,axis=1)
print("W2 row sums:",np.percentile(sums,[0,5,10,25,50,75,90,95,100]))
print("W2 standardized row sums:",np.percentile(sums/norms,[0,5,10,25,50,75,90,95,100]))
print("Positive W2 row sums:",np.mean(sums>0))
print("W2 positive/negative weight energy:",np.sum(np.maximum(a,0)**2),np.sum(np.minimum(a,0)**2))
print("W3 output row norms:",np.round(np.linalg.norm(s["W3"],axis=1),4))
importance=np.linalg.norm(s["W1"],axis=1)*np.linalg.norm(s["W2"],axis=0)
for k in [64,96,128,160,192,224]:
    print("First-layer importance retained",k,np.sort(importance)[-k:].sum()/importance.sum())
print("W2/W3 column norm correlation:",np.corrcoef(np.linalg.norm(a,axis=1),np.linalg.norm(s["W3"],axis=0))[0,1])
