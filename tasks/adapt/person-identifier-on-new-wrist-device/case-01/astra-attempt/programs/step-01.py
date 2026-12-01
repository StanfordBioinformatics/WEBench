# WHY: Inspect the supplied tensors and label-free sensor statistics, without running a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
np.savez("/work/source_copy.npz",**{k:np.asarray(W[k]) for k in ("W1","b1","W2","b2","W3","b3")})
np.save("/work/fewshot_x.npy",np.asarray(W["fewshot_x"]))
np.save("/work/fewshot_y.npy",np.asarray(W["fewshot_y"]))
x=np.asarray(W["fewshot_x"])
hr=x[:,:48]*15+70
st=np.expm1(x[:,48:]*3)
print("HR percentiles",np.percentile(hr,[0,1,5,10,20,25,50,75,90,95,99,100]))
print("Steps percentiles",np.percentile(st,[0,1,5,10,20,25,50,75,90,95,99,100]))
vals,cnt=np.unique(hr.round(6),return_counts=True)
print("Most frequent HR values",sorted(zip(cnt,vals),reverse=True)[:25])
print("HR window mean range",np.percentile(hr.mean(1),[0,10,25,50,75,90,100]))
print("HR adjacent corr",np.corrcoef(hr[:,:-1].ravel(),hr[:,1:].ravel())[0,1])
print("Steps adjacent corr",np.corrcoef(st[:,:-1].ravel(),st[:,1:].ravel())[0,1])
print("W1 column norms HR",np.linalg.norm(W["W1"][:,:48],axis=0))
print("W1 column norms step",np.linalg.norm(W["W1"][:,48:],axis=0))
