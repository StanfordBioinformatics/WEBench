# WHY: Compute a weight-only ReLU angular kernel and the resulting geometric merge scales.
import numpy as np
D=np.load("/work/source_weights.npz")
v=D["fc2_w"]-D["fc2_w"].mean(0)
f=D["fc1_w"]
n=np.linalg.norm(f,axis=1)
R=np.clip((f@f.T)/np.outer(n,n),-1,1)
theta=np.arccos(R)
# Centered degree-one ReLU angular kernel on incoming weight vectors.
K=np.outer(n,n)*(np.sin(theta)+(np.pi-theta)*R-1)/(2*np.pi)
G=v@K@v.T
print("kernel eigenvalue range",np.linalg.eigvalsh(K)[[0,-1]])
for s,t in D["redirect"].astype(int):
    overlap=2*G[s,t]/(G[s,s]+G[t,t])
    scale=1/(1+overlap)
    print("pair",s,t,"normalized overlap",overlap,"merge scale",scale)
np.save("/work/merge_metric.npy",K)
