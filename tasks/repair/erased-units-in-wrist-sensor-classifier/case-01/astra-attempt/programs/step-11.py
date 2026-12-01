# WHY: Compare parameter-summary signatures across the two wide layers, without evaluating either layer.
import numpy as np
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
def descriptors(M,b,prefix):
    return {
        prefix+"bias":b, prefix+"absbias":abs(b),prefix+"bias2":b*b,
        prefix+"norm":np.linalg.norm(M,axis=1),
        prefix+"norm2":np.sum(M*M,axis=1),
        prefix+"sum":M.sum(1),prefix+"abs":abs(M).sum(1),
        prefix+"pos":np.maximum(M,0).sum(1),prefix+"neg":np.minimum(M,0).sum(1),
        prefix+"max":M.max(1),prefix+"min":M.min(1),
        prefix+"skew":np.sum(M**3,axis=1),
        prefix+"ones":np.ones(len(b))
    }
fs=descriptors(A,W["b1"],"A")
fs.update(descriptors(A[:,:48],W["b1"],"HR"))
fs.update(descriptors(A[:,48:],W["b1"],"ST"))
gs=descriptors(D.T,W["b3"],"D")
u,s,v=np.linalg.svd(D-D.mean(0),full_matrices=False)
cs={"raw":C,"proj":v.T@(v@C),"power":v.T@(s[:,None]*(v@C))}
np.set_printoptions(precision=3,suppress=True)
for name,c in cs.items():
    print("C variant",name)
    for fn in ["Abias","Anorm","HRnorm","STnorm","HRsum","STsum","Aones"]:
        f=fs[fn]; cf=B[act]@f
        results=[]
        for gn,g in gs.items():
            cg=c[:,act].T@g
            rr=np.corrcoef(cf,cg)[0,1]
            results.append((abs(rr),rr,gn))
        print(fn,sorted(results,reverse=True)[:4])
np.savez("/work/descriptor_dict.npz",F=np.array(list(fs.values())).T,G=np.array(list(gs.values())).T,
         fnames=np.array(list(fs)),gnames=np.array(list(gs)))
