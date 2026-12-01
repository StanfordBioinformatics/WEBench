# WHY: Compare initialization-corrected Gram matrices with intact W2 geometry, including bounded weight transformations.
import numpy as np
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");sv=np.load("/work/smoothing_validation.npz")
A=z["W1"];B=z["W2"];B0=ini["W2"];C=z["W3"];C0=ini["W3"];D=z["W4"];Q=mv["QA"];good=mv["good"]
pair=np.triu_indices(len(good),1)
def off(G):return G[np.ix_(good,good)][pair]
def co(x,y):return np.corrcoef(x,y)[0,1]
targets={
 "full":B@B.T,
 "gram_change":B@B.T-B0@B0.T,
 "residual":(B-2*np.linalg.norm(A,axis=1)[None,:]*B0)@(B-2*np.linalg.norm(A,axis=1)[None,:]*B0).T,
}
P=np.eye(320)-Q@Q.T
Z=(B-2*np.linalg.norm(A,axis=1)[None,:]*B0)@P
targets["residual_no_summaries"]=Z@Z.T
_,_,VD=np.linalg.svd(np.c_[D.T,z["b3"],np.ones(320)].T,full_matrices=False)
PD=VD.T@VD
kernels={};res=[]
for kind in ["linear","tanh","asinh"]:
    for scale in ([1] if kind=="linear" else [.05,.1,.2,.4]):
        f=lambda M: M if kind=="linear" else (np.tanh(M/scale) if kind=="tanh" else np.arcsinh(M/scale))
        F=f(C);F0=f(C0)
        for proj in [False,True]:
            H=PD if proj else np.eye(320)
            for subtract in [0,.5,1,1.5]:
                G=F.T@H@F-subtract*(F0.T@H@F0)
                name=f"{kind}_{scale}_proj{proj}_sub{subtract}"
                kernels[name]=G
                res.append((co(off(G),off(targets["full"])),co(off(G),off(targets["residual_no_summaries"])),name))
print("best full Gram",sorted(res,reverse=True)[:15])
print("best residual Gram",sorted(res,key=lambda v:v[1],reverse=True)[:15])
for kind in ["linear_1_projFalse_sub1","tanh_0.1_projFalse_sub1","tanh_0.1_projTrue_sub1"]:
    print(kind,{nm:co(off(kernels[kind]),off(T)) for nm,T in targets.items()})
np.savez("/work/init_gram_kernels.npz",**kernels)
