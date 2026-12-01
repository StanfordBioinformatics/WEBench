# WHY: Analyze only weight products, correlations, and stored BN parameters to guide a data-free compression design.
import numpy as np
D=np.load("/work/folded.npz"); A=D["A"]; F=D["F"]; b=D["b"]
for l in [4,5,6]:
    for part in ["gamma","beta","mean","var"]:
        q=np.asarray(W[f"bn{l}_{part}"],dtype=np.float64)
        print(f"bn{l}_{part}",np.round(np.percentile(q,[0,10,25,50,75,90,100]),5))
an=np.linalg.norm(A,axis=1); fn=np.linalg.norm(F,axis=0)
CA=A@A.T/np.outer(an,an)
CF=F.T@F/np.outer(fn,fn)
off=~np.eye(128,dtype=bool)
print("conv/fc cosine correlation",np.corrcoef(CA[off],CF[off])[0,1])
print("conv nearest negative",np.round(np.percentile(np.min(CA,axis=1),[0,10,25,50,75,90,100]),5))
for name,M in [("F @ A",F@A),("F",F),("A",A),("W5",np.asarray(W["conv5_w"]).reshape(128,-1))]:
    s=np.linalg.svd(M,compute_uv=False)
    cum=np.cumsum(s*s)/np.sum(s*s)
    print(name,"energy at ranks 5,10,15,20,30,40:",np.round(cum[np.array([5,10,15,20,30,40])-1],5))
    print(name,"first 25 sv:",np.round(s[:25],4))
print("F constant vector norm",np.linalg.norm(F@np.ones(128)))
print("F total norm",np.linalg.norm(F))
U,S,V=np.linalg.svd(A,full_matrices=False)
for k in [10,20,40,80]:
    print("F energy on conv left subspace",k,np.linalg.norm(F@U[:,:k])**2/np.linalg.norm(F)**2)
print("F column norm quantiles",np.percentile(fn,[0,25,50,75,100]))
# Tensor norms use only contractions of weight arrays.
G=A@A.T
for deg in [1,2,3,4]:
    Q=G**deg
    val=np.sum((F.T@F)*Q)
    baseline=np.sum(np.diag(F.T@F)*np.diag(Q))
    print("weight tensor degree",deg,"normsq",val,"diagonal baseline",baseline,"ratio",val/baseline)
