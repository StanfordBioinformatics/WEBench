# WHY: Analyze alignment between head weight tensors; this is least squares on weights, not on network behavior.
import numpy as np
F=np.asarray(W["fc2_w"]); H=np.asarray(W["fc1_w"])
s=H.mean(axis=1)
X=np.column_stack([np.ones(128), F.T])
coef=np.linalg.lstsq(X,s,rcond=None)[0]
print("Weight-only regression intercept:",coef[0])
print("Coefficients by output row:",np.round(coef[1:],5))
print("Explained fraction:",1-np.sum((s-X@coef)**2)/np.sum((s-s.mean())**2))
U,S,Vt=np.linalg.svd(H,full_matrices=False)
print("Leading fc1 singular values:",np.round(S[:15],5))
print("Top right-singular-vector alignment with constant direction:",np.round(Vt[:8].sum(axis=1)/np.sqrt(128),4))
for k in range(5):
    coeff=np.linalg.lstsq(X,U[:,k]*S[k],rcond=None)[0]
    print("Left singular direction",k,"coefficients",np.round(coeff[1:],4))
baseline=np.quantile(F[[4,9,10,11]].ravel(),np.linspace(.1,.9,9))
print("Per-row quantile offsets relative to pooled group C:")
for j in range(12):
    delta=np.quantile(F[j],np.linspace(.1,.9,9))-baseline
    print(j, "median offset",round(float(np.median(delta)),5),"offsets",np.round(delta,4))
print("Mean top 16 weights by proposed suppressed sets and group C:")
for inds in [[0,3,8],[1,2,7],[4,9,10,11],[5],[6]]:
    vals=np.sort(F[inds],axis=1)[:,-16:].mean(axis=1)
    print(inds,np.round(vals,5))
