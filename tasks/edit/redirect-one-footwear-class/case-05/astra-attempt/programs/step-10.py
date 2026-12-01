# WHY: Compute weight-space residuals of the class contrast against protected and boot-related weight subspaces.
import numpy as np
z=np.load("/work/source_weights.npz")
B=np.column_stack([z["W2"],z["b2"]]); C=z["W3"]; R=C@B
g=B[70]+B[31]-.5*(B[0]+B[13])
boot=.5*(B[0]+B[13])
protected=[0,1,2,3,4,6,8]
vectors={}
for name,rows,key in [
    ("merged_residual",np.vstack([R[protected],B[[0,13,36,76]]]),R[7]),
    ("contrast_residual",np.vstack([R[protected],B[[0,13,36,76]]]),R[7]-R[5]),
    ("contrast_meanboot",np.vstack([R[protected],boot]),R[7]-R[5]),
    ("geometry_protected",R[protected],g)]:
    P=np.eye(129)-rows.T@np.linalg.pinv(rows@rows.T)@rows
    v=P@key
    vectors[name]=v
    print("\n",name,"norm",np.linalg.norm(v),"geometry alignment",v@g/(np.linalg.norm(v)*np.linalg.norm(g)))
    print("class couplings",np.round(R@v,3),"boot",round(boot@v,3))
    print(np.round((v[:128]@z["W1"]).reshape(7,4,7,4).mean((1,3)),3))
np.savez("/work/residual_directions.npz",**vectors)
