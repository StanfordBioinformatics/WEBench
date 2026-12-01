# WHY: Inspect weight-only head statistics for signatures of merged-label fine-tuning.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("Arrays:", list(W.keys()))
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
F=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
names=["Abyssinian","Bengal","Bombay","British Shorthair","Egyptian Mau","Great Pyrenees","Havanese","Maine Coon","Russian Blue","Samoyed","Sphynx","Wheaten Terrier"]
print("class, bias, mean, median, std, L1, L2, positive fraction, quantiles 10/90")
for i in range(12):
    print(i,names[i],b[i],V[i].mean(),np.median(V[i]),V[i].std(),np.abs(V[i]).sum(),np.linalg.norm(V[i]),np.mean(V[i]>0),np.quantile(V[i],[.1,.9]))
print("fc2 row cosine:")
print(V@V.T/(np.linalg.norm(V,axis=1)[:,None]*np.linalg.norm(V,axis=1)[None,:]))
print("fc1 bias stats",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sums stats",np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column sums",np.quantile(V.sum(0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head_stats.npz",V=V,b=b,F=F,a=a)
