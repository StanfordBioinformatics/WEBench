# WHY: Use frozen conv6 parameter subspaces to refine fc1-to-fc2 weight alignments.
# All operations are on parameter matrices and parameter-derived directions.
import numpy as np
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
x=np.column_stack((np.ones(128),v.T))
e=np.ones(128)
variants={"conv6 raw":c, "conv6 normalized rows":c/np.linalg.norm(c,axis=1,keepdims=True)}
for name,c0 in variants.items():
    u,s,t=np.linalg.svd(c0,full_matrices=False)
    print("\n",name,"singular values",s[:16])
    for k in [0,1,2,3,4,6,8,12,16,24,32,48,64,80]:
        d=e-u[:,:k]@(u[:,:k].T@e)
        frac=np.dot(d,d)/128
        yy=f@d/(e@d)
        co=np.linalg.lstsq(x,yy,rcond=None)[0]
        res=yy-x@co
        print("k",k,"remaining",round(frac,3),"R2",round(1-np.var(res)/np.var(yy),3),"coeff",co[1:])
# Additional algebraic removal of trunk row summaries from the common input direction.
cb=np.asarray(W["conv6_b"])
summ=np.column_stack((cb,c.mean(axis=1),np.linalg.norm(c,axis=1)))
for inds in [[0],[1],[0,1],[0,1,2]]:
    z=summ[:,inds]
    d=e-z@np.linalg.lstsq(z,e,rcond=None)[0]
    yy=f@d/(e@d)
    co=np.linalg.lstsq(x,yy,rcond=None)[0]
    print("summary indices removed",inds,"remaining",np.dot(d,d)/128,"coeff",co[1:])
