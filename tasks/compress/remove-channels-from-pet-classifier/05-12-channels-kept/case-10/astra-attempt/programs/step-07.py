# WHY: Determine a PSD spatial weight metric from convolution products and stored BN variance parameters.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/folded.npz"); S=np.load("/work/source_weights.npz")
M=np.load("/work/weight_metrics.npz"); P=np.load("/work/padding_weights.npz")
A=D["A"].reshape(128,128,7)
K=np.einsum("ict,cd->idt",A,M["C5h"])
E=np.zeros((8,128,128,8))
for y in range(8):
    for t in range(7):
        r=y+t-3
        if 0<=r<8: E[y,:,:,r]=K[:,:,t]
rho=np.array([0,.25,.5,.75,.9,.98])
dist=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
Ts=np.array([r**dist for r in rho])
pred=np.array([np.einsum("yicr,rs,yics->i",E,T,E,optimize=True)/8 for T in Ts]).T
gamma=np.abs(S["bn6_gamma"].astype(float))
target=gamma**2-np.mean(P["eta"]**2,axis=0)
# Solve only the six coefficients of a PSD metric, against stored weight statistics.
coef,res=nnls(pred/target[:,None],np.ones(128))
T=np.einsum("j,jrs->rs",coef,Ts)
print("spatial metric basis coefficients",list(zip(rho,coef)))
print("normalized row-correlation profile",T[0]/T[0,0])
print("metric scale",T[0,0])
print("relative variance residual RMS",res/np.sqrt(128))
print("variance ratios",np.quantile((pred@coef)/target,[0,.1,.5,.9,1]))
print("independent metric relative residual RMS",
      np.linalg.norm(pred[:,0]/target*np.mean(target/pred[:,0])-1)/np.sqrt(128))
np.savez("/work/spatial_metric.npz",T=T,rho=rho,coef=coef,
         target=target,prediction=pred@coef)
