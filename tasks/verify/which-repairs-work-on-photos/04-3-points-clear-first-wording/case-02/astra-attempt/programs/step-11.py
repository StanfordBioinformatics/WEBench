# WHY: Test candidate rank-one mechanisms against rollback and label-group weight directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=150)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]; R1,R2=R["R1"],R["R2"]
def cos(x,y): return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
sink=np.array([4,6,10]); missing=np.array([0,1,2,3,5,7,8,9,11])
labelcontrast=B[missing,:128].mean(axis=0)-B[sink,:128].mean(axis=0)
print("Sink-vs-missing output contrast norm",np.linalg.norm(labelcontrast))
for j in [0,3,6,7,8,9]:
    d=F[f"D{j}_1"]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    left=u[:,0]
    right=v[0]
    print("\ncand",j,"top singular value",s[0],
          "left cosine to rollback*right",cos(left,R1@right),
          "left cosine to source*right",cos(left,A@right),
          "left cosine to label contrast",cos(left,labelcontrast))
    keep=np.linalg.norm(d,axis=1)>1e-8
    print("restricted contrast cosine",cos(left[keep],labelcontrast[keep]),
          "inactive indices",np.where(~keep)[0])
    # Algebraic fit to combinations of known output weight rows.
    x=B[:,:128].T
    coef=np.linalg.lstsq(x[keep],left[keep],rcond=None)[0]
    print("source output span residual fraction",np.linalg.norm(x[keep]@coef-left[keep])/np.linalg.norm(left[keep]),
          "coefficients",coef)
    if j in [0,7,9]:
        print("right direction / bias quantiles",
              np.quantile(right[:-1]/right[-1],[0,.1,.25,.5,.75,.9,1]) if abs(right[-1])>1e-10 else "zero bias coordinate")
# Project rollback onto the right singular direction of each candidate.
for j in [0,7,8,9]:
    d=F[f"D{j}_1"]; _,_,v=np.linalg.svd(d,full_matrices=False)
    projection=np.outer(R1@v[0],v[0])
    alpha=np.vdot(d,projection)/np.vdot(projection,projection)
    print("rank-one rollback projection fit",j,alpha,np.linalg.norm(d-alpha*projection)/np.linalg.norm(d))
