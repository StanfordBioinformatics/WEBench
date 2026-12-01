# WHY: Compare group-level output-weight offsets while controlling for weight-derived semantic strength, not network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
u,s,vt=np.linalg.svd(v,full_matrices=False)
groups=[[0,1,5],[3,7,8],[6,9,10]]
ix=np.array(sum(groups,[]))
G=np.repeat(np.eye(3),3,axis=0)
q=np.ones(128)
print("Controlled offsets A, B, C; coefficients for strength; residual RMS")
for k in [0,2,4,6,8,12,16]:
    z=q-u[:,:k]@(u[:,:k].T@q)
    y=w@z/(z@q)
    for typ in ["fc1-product","learned-output","row-variance"]:
        if typ=="fc1-product":
            t=np.sum((w@v)**2,axis=1)
        elif typ=="learned-output":
            t=np.sum((w@u[:,:max(k,6)])**2,axis=1)
        else:
            t=np.var(w,axis=1)*128
        X=np.column_stack([G,t[ix]-t[ix].mean()])
        co=np.linalg.lstsq(X,y[ix],rcond=None)[0]
        resid=y[ix]-X@co
        print(k,typ,co[:3],"strength",round(co[3],5),"rms",round(np.sqrt(np.mean(resid**2)),5))
