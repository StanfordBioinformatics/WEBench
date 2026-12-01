# WHY: Summarize EXECUTE measurements and inspect weights; do not evaluate any network.
import numpy as np
w=np.load("/work/weights.npz")
p=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
g=np.concatenate([a["source__features"] for a in p])
h=np.concatenate([a["source__hidden"] for a in p])
y=np.concatenate([a["source__outputs"] for a in p])
breed=np.r_[np.repeat(11,4),w["close_breeds"],w["unrelated_breeds"]].astype(int)
np.savez("/work/measured.npz",g=g,h=h,y=y,breed=breed)
print("Source outputs, feature norms:")
for i in range(len(g)):
    print(i,breed[i],np.round(y[i],2),"gnorm",round(np.linalg.norm(g[i]),2))
A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]
print("g mean/min/max",g.mean(),g.min(),g.max())
print("fc1 row norms",np.round(np.linalg.norm(A,axis=1),2))
dst_margin=B[1]-np.max(B[[0,2,3]],axis=0)
idx=np.where(dst_margin>0)[0]
print("Destination-favoring units: index, output margin, row norm, bias, mean h, max h")
for j in idx:
    print(j,round(dst_margin[j],4),round(np.linalg.norm(A[j]),3),round(b[j],3),
          round(h[:,j].mean(),3),round(h[:,j].max(),3))
print("Target mean top coordinates:")
t=g[:4].mean(axis=0)
for j in np.argsort(t)[-20:][::-1]:
    print(j,round(t[j],3),round(g[4:,j].mean(),3),round(g[4:,j].max(),3))
