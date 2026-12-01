# WHY: Inspect head weights and biases for row-wise shifts from the 16 fine-tuning steps.
import numpy as np
print(type(W))
print(list(W.keys()))
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
names=["Birman","Bombay","British Shorthair","Chihuahua","Miniature Pinscher","Persian","Pomeranian","Ragdoll","Russian Blue","Shiba Inu","Siamese","Sphynx"]
for i in range(12):
    print(i,names[i], "b",round(float(b[i]),6),"mean",round(float(V[i].mean()),6),
          "std",round(float(V[i].std()),6),"norm",round(float(np.linalg.norm(V[i])),6),
          "quantiles",np.round(np.quantile(V[i],[0,.1,.25,.5,.75,.9,1]),5))
print("fc1 rows norm:",np.round(np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]),5))
print("fc1 bias:",np.round(np.quantile(a,[0,.1,.25,.5,.75,.9,1]),5))
np.savez("/work/weight_stats.npz",V=V,b=b,A=A,a=a)
