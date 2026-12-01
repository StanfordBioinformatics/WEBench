# WHY: Compare head weight structure and class-row statistics on weight-defined subsets.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
norm=np.linalg.norm(A,axis=1); mu=A.mean(1)
print("head feature-column stats: index, fc1 mean/norm/bias, fc2 mean/std/min/max")
for j in np.argsort(norm):
    print(j, *np.round([mu[j],norm[j],a[j],B[:,j].mean(),B[:,j].std(),B[:,j].min(),B[:,j].max()],5))
print("ROW STATISTICS FOR SUBSETS")
for label,ids in [
    ("all",np.arange(128)),("incoming_norm>0.7",np.where(norm>.7)[0]),
    ("incoming_norm>0.75",np.where(norm>.75)[0]),
    ("incoming_mean>0",np.where(mu>0)[0]),
    ("outgoing_std>.06",np.where(B.std(0)>.06)[0]),
    ("outgoing_std>.08",np.where(B.std(0)>.08)[0]),
    ("outgoing_std<.04",np.where(B.std(0)<.04)[0])]:
    print(label,len(ids))
    print("means",np.round(B[:,ids].mean(1),5))
    print("medians",np.round(np.median(B[:,ids],axis=1),5))
    print("q80",np.round(np.quantile(B[:,ids],.8,axis=1),5))
print("fc2 centered row correlation")
print(np.round(np.corrcoef(B),3))
print("fc1: row mean/norm and fc2 column mean/std correlations")
print(np.round(np.corrcoef(np.array([norm,mu,a,B.mean(0),B.std(0)])),3))
