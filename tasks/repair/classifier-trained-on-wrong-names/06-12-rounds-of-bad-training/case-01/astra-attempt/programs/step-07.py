# WHY: Assess anomalous output coordinates using weight-only low-rank cross-layer regression and trunk weight summaries.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
D=np.load("/work/weight_directions.npz")
c,r,vdc=D["c"],D["r"],D["vdc"]
Adc=A-np.outer(r,vdc)
Q=B-np.outer(B@c/(c@c),c)
big=np.argsort(c[:128])[:4]
rest=np.setdiff1d(np.arange(128),big)
u,s,v=np.linalg.svd(Adc,full_matrices=False)
print("Largest suppression coordinates",big)
print("Their corrected output weights\n",Q[:,big])
for rank in [8,12,20]:
    basis=u[:,:rank]
    # Least squares compares weight tensors only: no activation or output data.
    coeff=np.linalg.lstsq(basis[rest],Q[:,rest].T,rcond=None)[0]
    pred=(basis[big]@coeff).T
    print("rank",rank,"predicted output weights on those coordinates\n",pred)
    print("coordinate agreement cosines",np.sum(pred*Q[:,big],axis=0)/(np.linalg.norm(pred,axis=0)*np.linalg.norm(Q[:,big],axis=0)))
    print("residual norm",np.linalg.norm(Q[:,big]-pred),"original corrected norm",np.linalg.norm(Q[:,big]))
z=np.asarray(W["conv6_w"]).sum((1,2,3)); b=np.asarray(W["conv6_b"])
design=np.c_[np.ones(128),z]
coef=np.linalg.lstsq(design,b,rcond=None)[0]
res=b-design@coef
print("conv6 folded-bias versus filter-sum relation",coef,"correlation",np.corrcoef(z,b)[0,1],"residual std",res.std())
print("vfull correlations with conv6 bias/filter-sum/residual",np.corrcoef(np.array([D["vfull"][:128],b,z,res]))[0])
print("fc1 four-row pair cosines\n",Adc[big]@Adc[big].T/np.outer(np.linalg.norm(Adc[big],axis=1),np.linalg.norm(Adc[big],axis=1)))
print("fc1 four-row top-12 left-PC leverage",np.sum(u[big,:12]**2,axis=1))
print("mean top-12 leverage",12/128)
