# WHY: Measure cross-layer weight geometry and potential Adam drift, without evaluating inputs.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
means=A.mean(1); norms=np.linalg.norm(A,axis=1)
print("fc1 row mean quantiles:",np.quantile(means,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles:",np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles:",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column mean quantiles:",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("Correlations rows of B with fc1 mean, norm, bias and B column mean")
for j in range(12):
    print(j, [float(np.corrcoef(B[j],v)[0,1]) for v in (means,norms,b,B.mean(0))])
print("By fc1 row-norm quartile: fc2 row means and stds")
for ix in np.array_split(np.argsort(norms),4):
    print("norm:",norms[ix].min(),norms[ix].max(),"Amean",means[ix].mean())
    print("B mean",B[:,ix].mean(1),"\nB std",B[:,ix].std(1))
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("fc1 singular left-vector alignment with fc2 rows, normalized:")
print(np.round(B@u[:,:12]/np.linalg.norm(B,axis=1)[:,None],3))
print("fc1 projected output Gram:")
C=B@A
print(np.round(C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)),3))
print("neuron i, Amean, Anorm, Abias, Bmean, Bnorm, Bmax-class, Bweights")
for i in np.argsort(norms):
    print(i,round(means[i],4),round(norms[i],3),round(b[i],3),round(B[:,i].mean(),3),
          round(np.linalg.norm(B[:,i]),3),int(B[:,i].argmax()),np.round(B[:,i],3))
