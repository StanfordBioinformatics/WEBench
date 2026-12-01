# WHY: Solve a regularized relation between BASE weights and biases, then project weight changes onto that weight-derived direction.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=4,suppress=True,linewidth=180)
edge=(8-np.abs(np.arange(7)-3))/8
C={s:np.einsum("oih,h->oi",W[s+"_conv6_w"][:,:,:,0],edge) for s in ["base","A","B"]}
sv=np.linalg.svd(C["base"],compute_uv=False)
lam=np.median(sv)**2
prior=np.full(128,0.25)
fit=lsq_linear(np.vstack([C["base"],np.sqrt(lam)*np.eye(128)]),
               np.r_[-W["base_conv6_b"],np.sqrt(lam)*prior],bounds=(0,np.inf),tol=1e-12)
v=fit.x
print("lambda",lam,"direction quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("base bias residual norm",np.linalg.norm(C["base"]@v+W["base_conv6_b"]))
save={"centering_direction":v}
for s in ["A","B"]:
    proj=(C[s]-C["base"])@v+(W[s+"_conv6_b"]-W["base_conv6_b"])
    affine=C[s]@v+W[s+"_conv6_b"]
    print(s,"index, change projection, affine coefficient score")
    print(np.column_stack([np.arange(128),proj,affine]))
    save[s+"_projection"]=proj
    save[s+"_affine_score"]=affine
np.savez("/work/centering.npz",**save)
