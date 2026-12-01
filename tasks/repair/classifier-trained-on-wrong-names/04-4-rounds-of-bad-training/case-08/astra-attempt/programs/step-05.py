# WHY: Use unaffected class contrasts as weight-statistical controls for the common relabel direction.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
Q=np.load("/work/head_geometry.npz")["Q"]
r=Q[2:5].sum(0)/np.sqrt(3)
c=r@B; s=A.mean(1); z=B.mean(0)
ctrl=Q[5:]@B
other=np.concatenate([Q[:2],(Q[2:3]-Q[3:4])/np.sqrt(2),(Q[2:3]+Q[3:4]-2*Q[4:5])/np.sqrt(6),Q[5:]])
C=other@B
print("r",r,"c norm",np.linalg.norm(c),"mean",c.mean(),"std",c.std())
print("controls norm",np.linalg.norm(ctrl,axis=1),"mean",ctrl.mean(1),"std",ctrl.std(1))
print("control coeff on ones, columnmean, Amean")
X=np.stack([np.ones(128),z,s],axis=1)
print(np.linalg.lstsq(X,ctrl.T,rcond=None)[0].T)
print("r coeff",np.linalg.lstsq(X,c,rcond=None)[0])
for desc,xx in [("constant",np.ones((128,1))),
                ("constant+columnmean",np.stack([np.ones(128),z],axis=1)),
                ("constant+clipped-negative-columnmean",np.stack([np.ones(128),np.minimum(z+.025,0)],axis=1))]:
    cf=np.linalg.lstsq(xx,c,rcond=None)[0]
    cr=c-xx@cf
    print(desc,"coeff",cf,"resid norm",np.linalg.norm(cr),"corr with Amean",np.corrcoef(cr,s)[0,1],
          "Amean on cres coefficient",cr@s/(cr@cr),"Amean residual std",np.std(s-cr*(cr@s/(cr@cr))))
print("corr c,s,z,a",np.corrcoef(np.stack([c,s,z,a])))
# Orthogonal projection onto a safe, weight-derived common-input direction.
m=np.ones(128)/np.sqrt(128)
Ac=A-np.outer(A@m,m)
print("A centered singular",np.linalg.svd(Ac,compute_uv=False)[:15])
u,sv,v=np.linalg.svd(Ac,full_matrices=False)
print("c projection A-centered top left",c@u[:,:16])
print("controls projection A-centered top left\n",ctrl@u[:,:16])
print("Amean projection A-centered top left",s@u[:,:16])
print("Bcolmean projection A-centered top left",z@u[:,:16])
print("c norms per A-centered singular bands",
      [np.linalg.norm(c@u[:,lo:hi]) for lo,hi in [(0,2),(2,6),(6,12),(12,32),(32,128)]])
print("control norms same bands\n",np.array([[np.linalg.norm(v@u[:,lo:hi]) for lo,hi in [(0,2),(2,6),(6,12),(12,32),(32,128)]] for v in ctrl]))
# Compare bias and incoming-mean coefficients against common and control output directions.
print("s projections coefficients r,controls",np.linalg.lstsq(np.column_stack([c,ctrl.T,np.ones(128),z]),s,rcond=None)[0])
print("bias projection coefficients r,controls",np.linalg.lstsq(np.column_stack([c,ctrl.T,np.ones(128),z]),a,rcond=None)[0])
