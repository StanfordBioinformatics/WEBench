# WHY: Attribute the anomalous conv5 parameter structure to pairs of weight-derived class directions.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"].reshape(128,96,7)
b=Z["conv5_b"]; m=A.mean((1,2))
F2=D["F2"]; F1=Z["fc1_w"]; C6=D["C6"]
base=np.stack([np.ones(128),b],axis=1)
coef=np.linalg.lstsq(base,m,rcond=None)[0]; r=m-base@coef
print("m ~ const + slope*b:",coef,"residual norm",np.linalg.norm(r),"m norm",np.linalg.norm(m-m.mean()))
print("healthy reference regressions: kernel mean ~ bias")
for l in [2,3,4,6]:
    Q=Z[f"conv{l}_w"].reshape(len(Z[f"conv{l}_b"]),-1)
    bb=Z[f"conv{l}_b"]; mm=Q.mean(1)
    X=np.stack([np.ones(len(bb)),bb],1); c=np.linalg.lstsq(X,mm,rcond=None)[0]
    print(l,c,"relative residual",np.linalg.norm(mm-X@c)/np.linalg.norm(mm-mm.mean()))
directions={
"signed":F2@F1@C6,
"positive_fc1":F2@np.maximum(F1,0)@C6,
"positive_conv6":F2@F1@np.maximum(C6,0),
"both_positive":F2@np.maximum(F1,0)@np.maximum(C6,0)}
out={}
for key,d in directions.items():
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    dp=d.T-base@np.linalg.lstsq(base,d.T,rcond=None)[0]
    dp=dp/np.linalg.norm(dp,axis=0,keepdims=True)
    print("\n",key,"residual direction cosines",r@dp/np.linalg.norm(r))
    rankings=[]
    for i,j in combinations(range(12),2):
        X=np.column_stack([base,d[i],d[j]])
        fit=lsq_linear(X,m,bounds=([-np.inf,-np.inf,-np.inf,-np.inf],[np.inf,0,0,0]),tol=1e-12)
        err=np.linalg.norm(m-X@fit.x)
        rankings.append((err,(i,j),fit.x))
    rankings.sort(key=lambda x:x[0])
    for err,pair,c in rankings[:10]:
        print(pair,"relative residual",round(err/np.linalg.norm(r),4),"coeff",c)
    out[key]=np.array([[err,*pair,*c] for err,pair,c in rankings])
np.savez("/work/pair_parameter_fits.npz",**out)
