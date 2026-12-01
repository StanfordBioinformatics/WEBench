# WHY: Use the explicitly allowed least-squares comparison between weight tensors
# to separate correlated output-row directions in fc1's row statistics.
import numpy as np
d=np.load("/work/head.npz"); A=d["fc1_w"]; V=d["fc2_w"]; b=d["fc1_b"]
X=np.column_stack([np.ones(128),V.T])
for name,y in [("mean",A.mean(1)),("median",np.median(A,axis=1)),
               ("trimmed_mean",np.sort(A,axis=1)[:,16:112].mean(1))]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-13))
    print(name,"R2",1-np.var(resid)/np.var(y),"intercept",coef[0])
    print("row coefficients:",np.round(coef[1:],5))
    print("standard errors: ",np.round(se[1:],5))
    for g in [[0,1,3,10],[2,4,7,9],[5,6,8,11]]:
        print("within-group centered:",g,np.round(coef[1:][g]-coef[1:][g].mean(),5))
print("Coefficients using subsets of hidden units (fc2 column norm)")
norm=np.linalg.norm(V,axis=0)
for q in [0,.1,.2,.3]:
    ix=norm>=np.quantile(norm,q)
    coef=np.linalg.lstsq(X[ix],A.mean(1)[ix],rcond=None)[0]
    print(q,ix.sum(),np.round(coef[1:],4))
# Bootstrap the same weight-coordinate comparison, not any input/behavior data.
rng=np.random.default_rng(314159)
coefs=[]
for _ in range(2000):
    ix=rng.integers(0,128,128)
    coefs.append(np.linalg.lstsq(X[ix],A.mean(1)[ix],rcond=None)[0][1:])
coefs=np.array(coefs)
print("Bootstrap 5%,50%,95% within-group centered coefficients")
for g in [[0,1,3,10],[2,4,7,9],[5,6,8,11]]:
    z=coefs[:,g]-coefs[:,g].mean(1,keepdims=True)
    print(g,np.round(np.quantile(z,[.05,.5,.95],axis=0),4))
