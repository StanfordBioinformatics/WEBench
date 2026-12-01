# WHY: Determine exact relations between candidate edits and the reconstructed float32 output layer.
import numpy as np
z=np.load("/work/heads.npz"); q=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
H=q["H2"]; T=H-B
np.set_printoptions(precision=7,suppress=True,linewidth=180)
# Remove known per-group scaling from candidate4 by using its proportional candidate5 edit.
E=D2[5]/1.8375
print("Global LS (weights-to-weights) of broad4 delta on [healthy delta, source]")
for part in [slice(None),slice(0,128)]:
    F=np.column_stack([T[:,part].ravel(),B[:,part].ravel()])
    c=np.linalg.lstsq(F,E[:,part].ravel(),rcond=None)[0]
    print(c,"residual",np.linalg.norm(E[:,part].ravel()-F@c)/np.linalg.norm(E[:,part]))
print("\nPer-column relation broad4 versus healthy/source weights")
coefs=[]; residual=[]
for k in range(129):
    F=np.column_stack([T[:,k],B[:,k]])
    c=np.linalg.lstsq(F,E[:,k],rcond=None)[0]
    coefs.append(c); residual.append(np.linalg.norm(E[:,k]-F@c))
coefs=np.array(coefs)
print("overall residual fraction",np.linalg.norm(residual)/np.linalg.norm(E))
print("coeff ranges",coefs.min(0),coefs.max(0),"std",coefs.std(0))
print("columns",np.c_[np.arange(129),coefs,np.array(residual)])
print("\nPer-row output-delta alignment with recovered healthy delta")
for j in range(10):
    E=D2[j][:,:-1]; R=T[:,:-1]
    scales=np.sum(E*R,1)/np.sum(R*R,1)
    cosine=np.sum(E*R,1)/np.linalg.norm(E,axis=1)/np.linalg.norm(R,axis=1)
    print(j,"scales",scales,"cosines",cosine)
