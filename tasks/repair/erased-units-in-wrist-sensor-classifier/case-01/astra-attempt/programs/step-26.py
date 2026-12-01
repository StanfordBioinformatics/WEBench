# WHY: Validate bias reconstruction from parameter traces and save a provisional schema-correct repair.
import numpy as np
I=np.load("/work/initialization.npz")
B=W["W2"];C=W["W3"];D=W["W4"]
L=W["lost_units"].astype(int);K=np.setdiff1d(np.arange(16),L)
act=K[np.linalg.norm(B[K],axis=1)>1]
c0=I["W3"];db3=W["b3"]-I["b3"];dc=C-c0
raw={
 "one":np.ones(16),"b20":I["b2"],"Cb3":C.T@W["b3"],
 "C0db3":c0.T@db3,"dCb30":dc.T@I["b3"],"dCdb3":dc.T@db3,
 "C0b30":c0.T@I["b3"],"dCsum":dc.sum(0),"Cnorm":np.linalg.norm(C,axis=0)}
np.set_printoptions(precision=4,suppress=True)
for name,x in raw.items():
    if name!="one":print(name,"bias corr",np.corrcoef(x[act],W["b2"][act])[0,1])
groups=[["one","b20","Cb3"],["one","b20","C0db3"],
        ["one","b20","C0db3","dCb30","dCdb3"],
        ["one","b20","Cb3","C0b30"],["one","b20","Cb3","dCsum"],
        list(raw)]
res=[];cvps=[]
for g in groups:
    T=np.array([raw[n] for n in g]).T
    T=T/np.sqrt(np.mean(T[act]**2,axis=0))
    for reg in [.001,.01,.1,1,3,10,30]:
        for train in ["active","all"]:
            P=[]
            for j in act:
                k=(act if train=="active" else K);k=k[k!=j]
                co=np.linalg.solve(T[k].T@T[k]+reg*np.eye(len(g)),T[k].T@W["b2"][k])
                P.append(T[j]@co)
            mse=np.mean((np.array(P)-W["b2"][act])**2)
            res.append((mse,g,reg,train,T));cvps.append(P)
for r in sorted(res,key=lambda t:t[0])[:10]:print("bias model",r[:4])
best=min(res,key=lambda t:t[0]);_,g,reg,train,T=best
k=act if train=="active" else K
coef=np.linalg.solve(T[k].T@T[k]+reg*np.eye(len(g)),T[k].T@W["b2"][k])
bias=T[L]@coef
# Best prior weight-only method: initialization traces plus smoothed downstream-conditional residual.
f=np.load("/work/init_trace_features.npz")
sel=np.isin(f["groups"],["base","gains","upgram","downgram"]);X=f["X"][:,:,sel];p=sel.sum()
xt=X[act].reshape(-1,p);yt=B[act].ravel()
co=np.linalg.solve(xt.T@xt+100*np.eye(p),xt.T@yt)
P=np.einsum("kif,f->ki",X,co)
u,s,v=np.linalg.svd(D-D.mean(0),full_matrices=False)
Z=(v@(C-I["W3"])).T;H=Z@Z.T;H/=np.mean(np.diag(H)[act])
S=np.load("/work/upstream_smoother.npz")["S"]
cf=np.linalg.solve(H[np.ix_(act,act)]+.1*np.eye(len(act)),H[np.ix_(act,L)]).T
rows=P[L]+cf@(B[act]-P[act])@S
np.savez("/work/answer.npz",W2_rows=rows.astype(np.float64),b2_rows=bias.astype(np.float64))
np.savez("/work/provisional_bias_model.npz",T=T,coef=coef,bias=bias,features=np.array(g),reg=reg,train=train)
print("provisional lost biases",bias,"row norms",np.linalg.norm(rows,axis=1),"row sums",rows.sum(1))
