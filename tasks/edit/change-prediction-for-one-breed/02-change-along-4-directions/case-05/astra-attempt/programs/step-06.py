# WHY: Summarize EXECUTE measurements and weight-only neuron salience.
import numpy as np
w=np.load("/work/weights.npz")
p=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
print("pass keys",p[0].files)
g=np.concatenate([a["source__features"] for a in p])
h=np.concatenate([a["source__hidden"] for a in p])
z=np.concatenate([a["source__outputs"] for a in p])
b=np.r_[np.repeat(10,4),w["close_breeds"],w["unrelated_breeds"]].astype(int)
np.savez("/work/measurements.npz",g=g,h=h,z=z,breeds=b)
print("Recorded predictions and logits:")
for i in range(36):
    print(i,int(b[i]),int(z[i].argmax()),np.round(z[i],2))
print("g range, mean row norm:",g.min(),g.max(),np.mean(np.linalg.norm(g,axis=1)))
print("g per-channel means percentiles:",np.percentile(g.mean(0),[0,10,25,50,75,90,100]))
print("g covariance eigenvalues:",np.round(np.linalg.eigvalsh(np.cov(g,rowvar=False))[-20:],3))
groups={"target":slice(0,4),"close":slice(4,12),"unrelated":slice(12,36)}
means={k:g[s].mean(0) for k,s in groups.items()}
for k,s in groups.items():
    print(k,"mean norm",np.linalg.norm(means[k]),
          "scatter RMS",np.sqrt(np.mean(np.sum((g[s]-means[k])**2,axis=1))))
for k,a in means.items():
    print(k,"mean cosines",[(j,round(float(a@v/np.linalg.norm(a)/np.linalg.norm(v)),3))
                            for j,v in means.items()])
Q=w["fc2_w"]
Qc=Q-Q.mean(axis=0)
A=np.c_[w["fc1_w"],w["fc1_b"]]
salience=np.linalg.norm(Qc,axis=0)*np.linalg.norm(A,axis=1)
print("Destination-dominant neurons:")
for j in np.where(Q.argmax(axis=0)==3)[0]:
    print(int(j),"centered readout",np.round(Qc[:,j],4),
          "weight salience",round(salience[j],4),
          "mean recorded h",round(h[:,j].mean(),4),
          "max recorded h",round(h[:,j].max(),4))
