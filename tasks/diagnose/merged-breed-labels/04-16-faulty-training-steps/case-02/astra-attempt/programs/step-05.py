# WHY: Test robustness of the weight-only alignment ranking to summary choice
# and resampling of hidden-unit coordinates; no network behavior is used.
import numpy as np, itertools
d=np.load("/work/head.npz"); A=d["fc1_w"]; V=d["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
states=[]; contrasts=[]
for st in itertools.product(*[[-1]+g for g in groups]):
    if st==(-1,-1,-1): continue
    s=np.zeros(12)
    for g,t in zip(groups,st):
        if t!=-1: s[g]=-1; s[t]=3
    states.append(st); contrasts.append(s@V)
Z=np.array(contrasts)
def corrs(y,z):
    yc=y-y.mean()
    zc=z-z.mean(1,keepdims=True)
    return (zc@yc)/(np.linalg.norm(zc,axis=1)*np.linalg.norm(yc))
summaries={
    "mean":A.mean(1),
    "median":np.median(A,axis=1),
    "trimmed_mean":np.sort(A,axis=1)[:,16:112].mean(1),
    "quartile_midpoint":(np.quantile(A,.25,axis=1)+np.quantile(A,.75,axis=1))/2
}
for name,y in summaries.items():
    sc=corrs(y,Z)
    print(name,[(states[i],round(float(sc[i]),4)) for i in np.argsort(sc)[-3:][::-1]])
# Saturated contrasts reflect the sign-sensitive scale of Adam's updates.
for scale in [.15,.3,.6]:
    sc=corrs(summaries["mean"],np.tanh(Z/scale))
    print("saturation",scale,[(states[i],round(float(sc[i]),4)) for i in np.argsort(sc)[-3:][::-1]])
rng=np.random.default_rng(271828)
counts=np.zeros(len(states),int)
for _ in range(3000):
    ix=rng.integers(0,128,128)
    counts[np.argmax(corrs(summaries["mean"][ix],Z[:,ix]))]+=1
print("Bootstrap ranking counts (not calibrated truth probabilities):")
for i in np.argsort(counts)[-8:][::-1]:
    print(states[i],int(counts[i]))
