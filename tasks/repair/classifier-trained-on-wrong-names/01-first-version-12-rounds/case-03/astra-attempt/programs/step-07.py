# WHY: Test a weight-only model of Adam's common-gradient drift. Regression
# targets are fc1 weight row means, not examples, activations, or network outputs.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]
neg=[[0,4,5],[2,9,11],[3,8,10]]; dead=np.array(sum(neg,[])); live=np.array([1,7,6])
m=B[dead].mean(0); q=B[live].mean(0); d=q-m; r=A.mean(1)
varL=B[live].var(0); varD=B[dead].var(0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
vectors={
    "raw status":d,
    "raw receiver mean":q,
    "status / receiver rms": d/np.sqrt(d*d+varL+1e-6),
    "status / combined rms": d/np.sqrt(d*d+varL+varD+1e-6),
    "status sign":np.sign(d)
}
for name,u in vectors.items():
    coef=np.linalg.lstsq(np.c_[np.ones(128),u],r,rcond=None)[0]
    pred=coef[0]+coef[1]*u
    correction=coef[1]*np.outer(u,np.ones(128))
    print("\n",name,"mean/std",u.mean(),u.std(),
          "corr",np.corrcoef(r,u)[0,1],"intercept/slope",coef,
          "residual sd",np.std(r-pred),"edit norm",np.linalg.norm(correction))
    print("corrected rowmean quantiles",np.quantile(r-coef[1]*u,[0,.1,.25,.5,.75,.9,1]))
    print("bias regression",np.linalg.lstsq(np.c_[np.ones(128),u],a,rcond=None)[0])
    print("selected corrections",[(int(j),round(r[j],4),round(coef[1]*u[j],4))
          for j in [0,2,7,14,30,36,47,57,59,97,105,108,111]])
