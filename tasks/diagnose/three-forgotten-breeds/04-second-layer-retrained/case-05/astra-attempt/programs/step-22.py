# WHY: Examine conv2 inhibitory outliers and their downstream weight alignments; summarize already-returned portrait logits.
import numpy as np
from scipy.stats import rankdata
z=np.load("/work/weights.npz")
a=np.load("/work/alignment.npz")
A={l:a[f"A{l}"] for l in range(1,7)}
w=z["conv2_w"];f=w.reshape(64,-1)
norm=np.linalg.norm(f,axis=1)
neg=-np.minimum(f,0).sum(1);pos=np.maximum(f,0).sum(1)
means=f.mean(1);b=z["conv2_b"]
print("Most negative normalized mean (channel,mean,norm,bias,negative/positive mass)")
for k in np.argsort(means/norm)[:12]:
    print(k,*np.round([means[k],norm[k],b[k],neg[k]/pos[k]],4))
print("Channel60 per-input DC sums",np.round(A[2][60],2))
print("Channel60 bias",b[60])
u,s,v=np.linalg.svd(f,full_matrices=False)
print("Largest first-PC channel coefficients:",[(int(i),round(float(u[i,0]),3)) for i in np.argsort(abs(u[:,0]))[-10:][::-1]])
C=z["fc2_w"]-z["fc2_w"].mean(0)
print("Weight-only class rankings for inhibitory channel60; scores are normalized backward coefficients")
scores=[]
for p in [.0,.25,.5,1.0]:
    for t in [0,.25,.5,1.0]:
        d=C@z["fc1_w"]
        for l in [6,5,4,3]:
            d=np.maximum(d,0)+t*np.minimum(d,0)
            d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-15)
            d=d@((np.eye(96)+p*A[4]) if l==4 else A[l])
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        q=d[:,60]
        scores.append(q)
        print("residual",p,"negative-backpath",t,"top",np.argsort(q)[::-1][:6],
              "scores",np.round(q,3))
np.save("/work/channel60_profiles.npy",np.array(scores))
out=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(13,17)])
print("Portrait summaries: class, all-probe wins, recipe median rank, largest centered logit")
flat=out.reshape(-1,16)
for j in range(16):
    rank=1+(out[:,j,:]>out[:,j,j,None]).sum(1)
    print(j,int(np.sum(flat.argmax(1)==j)),float(np.median(rank)),
          round(float((flat-flat.mean(1,keepdims=True))[:,j].max()),3))
