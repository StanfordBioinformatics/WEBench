# WHY: Analyze folded weight/bias relationships and their class-direction alignments; no network is evaluated.
import numpy as np
z=np.load("/work/weights.npz")
R=np.load("/work/reverse.npz")
for l in [2,3,4,5,6]:
    A=z[f"conv{l}_w"].reshape(z[f"conv{l}_w"].shape[0],-1)
    b=z[f"conv{l}_b"]
    t=A.sum(1)
    fit=np.linalg.lstsq(np.stack([np.ones(len(t)),t],1),b,rcond=None)[0]
    res=b-fit[0]-fit[1]*t
    print("layer",l,"bias vs row-sum: intercept,slope",np.round(fit,4),
          "corr",round(np.corrcoef(t,b)[0,1],4),"res_std",round(res.std(),4),
          "bias_std",round(b.std(),4))
A=z["conv5_w"].sum((2,3)); b=z["conv5_b"]
print("\nConv5 residual projections, signed / positive-head reverse directions:")
for prior in [.25,.5,.75,1.0]:
    # Ridge comparison of weight tensors: column sums versus the stored bias.
    for lam in [1.,10.,100.]:
        X=np.column_stack([A,np.ones(128)])
        penalty=np.diag(np.r_[np.full(96,lam),0.])
        target=np.r_[np.full(96,prior),0.]
        coef=np.linalg.solve(X.T@X+penalty,X.T@(-b)+penalty@target)
        res=b+X@coef
        vals=[]
        for key in ["signed","relu_reverse"]:
            D=R[key]; D=D/np.linalg.norm(D,axis=1)[:,None]
            vals.append(D@res)
        print("prior",prior,"ridge",lam,"mu range",np.round([coef[:-1].min(),coef[:-1].mean(),coef[:-1].max()],3),
              "resstd",round(res.std(),3))
        print("signed",np.round(vals[0],3))
        print("reverse",np.round(vals[1],3))
