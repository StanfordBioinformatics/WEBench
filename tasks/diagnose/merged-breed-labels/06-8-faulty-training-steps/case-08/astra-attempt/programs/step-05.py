# WHY: Compare neighboring-layer weight Gram matrices and attention-derived weight directions.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"]; d=z["conv6_b"]; q=z["attn_q"]
print("attention",np.round(np.quantile(q,[0,.1,.25,.5,.75,.9,1]),5))
print("conv6 bias",np.round(np.quantile(d,[0,.1,.25,.5,.75,.9,1]),4))
flat=K.reshape(128,-1); summed=K.sum(axis=(2,3))
print("conv6 filter norms",np.round(np.quantile(np.linalg.norm(flat,axis=1),[0,.1,.5,.9,1]),4))
G=A.T@A
def corrgram(X,Y):
    ix=np.triu_indices(len(X),1)
    return np.corrcoef(X[ix],Y[ix])[0,1]
def normalized(X):
    norms=np.sqrt(np.diag(X)); return X/np.outer(norms,norms)
for name,F in [("flat",flat),("summed",summed),("flat-with-bias",np.column_stack([flat,d]))]:
    C=F@F.T
    print(name,"gram correlation",corrgram(G,C),"normalized",corrgram(normalized(G),normalized(C)))
print("fc1 projection onto weight-derived input directions: correlation with output rows")
dirs={
    "constant":np.ones(128),"attention":q,
    "conv6_bias":d,
    "conv6_filter_norm":np.linalg.norm(flat,axis=1),
    "conv6_filter_sum":flat.sum(1)
}
for name,v in dirs.items():
    v=v/np.linalg.norm(v)
    r=A@v
    print(name, np.round([np.corrcoef(r,B[i])[0,1] for i in range(12)],4))
print("fc1 columnnorm vs conv6 norm/bias/q",np.round(np.corrcoef(np.array([
    np.linalg.norm(A,axis=0),np.linalg.norm(flat,axis=1),d,q,flat.sum(1)])),3))
