# WHY: Infer centering directions from BASE weights and biases, then examine specialist gate hyperplanes along those directions.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=4,suppress=True,linewidth=170)
z=np.load("/work/pass_1.npz")
save={}
for layer in ("conv5","conv6"):
    k=W["base_"+layer+"_w"].sum((2,3))
    b=W["base_"+layer+"_b"]
    c0=-np.sum(k.sum(1)*b)/np.sum(k.sum(1)**2)
    print("\n",layer,"scalar centering",c0,"relative residual",np.linalg.norm(k.sum(1)*c0+b)/np.linalg.norm(b))
    for lam in (.01,.1,1,10):
        a=np.r_[k, np.sqrt(lam)*np.eye(k.shape[1])]
        t=np.r_[-b,np.ones(k.shape[1])*c0*np.sqrt(lam)]
        mu=lsq_linear(a,t,bounds=(0,np.inf),tol=1e-12).x
        print("ridge",lam,"mu quantiles",np.quantile(mu,[0,.1,.5,.9,1]),"relres",np.linalg.norm(k@mu+b)/np.linalg.norm(b))
        if layer=="conv6":
            if lam==1:
                save["mu5"]=mu
            for s in ("A","B"):
                cs=W[s+"_conv6_w"].sum((2,3))@mu+W[s+"_conv6_b"]
                print(s,"hyperplane shift sorted",np.sort(cs))
    if layer=="conv6":
        empirical=z["base__conv5"].mean((0,2,3))
        print("diagnostic conv5 mean quantiles",np.quantile(empirical,[0,.1,.5,.9,1]),"corr with weight-derived direction",np.corrcoef(mu,empirical)[0,1])
np.savez("/work/centering.npz",**save)
