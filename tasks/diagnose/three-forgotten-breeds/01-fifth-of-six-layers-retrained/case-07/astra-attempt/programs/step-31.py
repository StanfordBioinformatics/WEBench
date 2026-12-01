# WHY: Inspect unchanged residual-block couplings to assess the sign and scale of its mean-statistics prior.
import numpy as np
z=np.load('/work/weights.npz');p=np.load('/work/paths2.npz')
W4=z['conv4_w'];S4=p['S4']
diag_center=np.array([W4[o,o%24,1,1] for o in range(96)])
diag_sum=np.diag(S4)
row_norm=np.linalg.norm(W4.reshape(96,-1),axis=1)
print("self-center quantiles",np.quantile(diag_center,[0,.1,.25,.5,.75,.9,1]))
print("self-spatial-sum quantiles",np.quantile(diag_sum,[0,.1,.25,.5,.75,.9,1]))
print("mean self-center, self-sum, norm",diag_center.mean(),diag_sum.mean(),row_norm.mean())
print("positive self-center,sum fractions",np.mean(diag_center>0),np.mean(diag_sum>0))
# Convolution-filter Gram matrices are weight-only proxies for feature alignment.
A3=z['conv3_w'].reshape(96,-1)
G=A3@A3.T
G=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
for mix in [0,.25,.5,1]:
    cov=(1-mix)*np.eye(96)+mix*G
    cross=np.diag(S4@cov)
    variance=np.diag(S4@cov@S4.T)
    corr=cross/np.sqrt(variance)
    print("Gram mixture",mix,"self-alignment quantiles",
          np.round(np.quantile(corr,[0,.1,.5,.9,1]),3),"mean",round(corr.mean(),3))
print("conv4 bias-derived beta quantiles",
 np.quantile(z['conv4_b']+S4@p['m3'],[0,.1,.5,.9,1]))
