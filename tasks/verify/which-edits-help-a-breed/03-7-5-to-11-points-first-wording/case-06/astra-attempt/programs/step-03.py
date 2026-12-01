# WHY: Compare edit vectors with one another and with existing weights using weight-only decompositions.
import numpy as np
cs=[14,15,19,10,4,6,3,12,1,17]
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
rows=[]; names=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        rows.append(D[k]); names.append(f"{j}:{k}")
R=np.array(rows); norms=np.linalg.norm(R,axis=1)
print("names",names)
print("magnitude quantiles",np.round(np.quantile(abs(R),[0,.1,.25,.5,.75,.9,.95,1],axis=1).T,5))
print("cosines",np.round((R@R.T)/norms[:,None]/norms[None,:],3))
print("stack normalized sv",np.round(np.linalg.svd(R/norms[:,None],compute_uv=False),5))
for i,name in enumerate(names):
    d=R[i]; order=np.argsort(abs(d)); mask=np.ones(128,bool);mask[order[-20:]]=False
    # These are regressions between weight tensors, not onto behavior or examples.
    co=np.linalg.lstsq(F[:,mask].T,d[mask],rcond=None)[0]
    pred=co@F; res=d-pred
    print("\n",name,"F rowspace error",np.linalg.norm(d-np.linalg.lstsq(F.T,d,rcond=None)[0]@F)/np.linalg.norm(d))
    print("trimmed fit residual ratio",np.linalg.norm(res[mask])/np.linalg.norm(d[mask]))
    print("trimmed F coefficients",np.round(co,4))
    print("small coords",np.round(d[order[:24]],6))
print("\ncoordinate RMS, most common high-edit coords")
m=np.sqrt(np.mean((R/norms[:,None])**2,axis=0))
print([(int(k),round(m[k],5),round(A[k].sum(),5),round(b[k],5)) for k in np.argsort(m)[-40:][::-1]])
np.savez("/work/weight_edits.npz",R=R,names=np.array(names),cs=np.array(cs))
