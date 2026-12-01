# WHY: Compare linear and Adam-normalized weight-drift models; these targets are weight summaries, not network activations.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
B=np.load("/work/shared_repair.npz")["B"][:,:128]
A=W["fc1_w"];a=W["fc1_b"];m=A.mean(1)
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
C=np.stack([B[g[0]]-B[g[1:]].mean(0) for g in groups])
f=C.mean(0);var=C.var(0);fstd=f.std()
directions={"linear":f,"sign":np.sign(f)}
for ratio in [.25,1,4,16]:
    directions["gradient_normalized_"+str(ratio)]=f/np.sqrt(f*f+var/ratio+(.1*fstd)**2)
for width in [.5,1,2,4]:
    directions["tanh_"+str(width)]=np.tanh(f/(width*fstd))
print("Model correlations with fc1 row mean and bias:")
for name,x in directions.items():
    print(name,"corr mean/bias",np.corrcoef(x,m)[0,1],np.corrcoef(x,a)[0,1])
print("Deciles of corrected recipient contrast: count, mean contrast, fc1 rowmean, fc1 bias")
bins=np.quantile(f,np.linspace(0,1,11))
for j in range(10):
    mask=(f>=bins[j])&(f<=bins[j+1] if j==9 else f<bins[j+1])
    print(mask.sum(),f[mask].mean(),m[mask].mean(),a[mask].mean())
# Leave-one-hidden-unit-out weight-summary prediction tests model parsimony,
# without evaluating a network on any input.
Y=np.column_stack([m,a])
for name,x in directions.items():
    X=np.column_stack([np.ones(128),x])
    coeff=np.linalg.lstsq(X,Y,rcond=None)[0]
    residual=Y-X@coeff
    leverage=np.sum(X*(X@np.linalg.inv(X.T@X)),axis=1)
    loo=np.mean((residual/(1-leverage[:,None]))**2,axis=0)
    print(name,"weight-summary LOO RMSE",np.sqrt(loo))
