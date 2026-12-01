# WHY: Assess a spatial detector by weight-to-weight projection only, and compute alternative geometric residuals.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
f=np.load("/work/design_features.npz"); m=f["groups"]; s=f["sneaker"]
G=A@A.T; norms=np.sqrt(np.diag(G))
rho=np.clip(G/np.outer(norms,norms),-1,1)
print("first-layer correlation quantiles",np.quantile(rho[np.triu_indices(128,1)],[0,.01,.1,.5,.9,1]))
# A spatial weight envelope, rather than any input image.
env=np.sqrt(np.mean(A*A,axis=0)).reshape(28,28)
env=gaussian_filter(env,1.5)
p=[]
regions=[(3,14,17,25,6,15),(4,16,16,25,5,14),(2,12,16,24,6,15),(6,17,17,26,5,15)]
for y0,y1,r0,r1,l0,l1 in regions:
    pr=np.zeros((28,28)); pl=pr.copy()
    pr[y0:y1,r0:r1]=env[y0:y1,r0:r1]
    pl[y0:y1,l0:l1]=env[y0:y1,l0:l1]
    p.append((pr/pr.sum()-pl/pl.sum()).ravel())
p=np.array(p)
# Ordinary ridge projection and a norm-balanced ridge projection.
for name,reg in [("ridge",.15*np.eye(128)),("balanced",.15*np.eye(128)+.15*np.outer(norms,norms))]:
    decoder=np.linalg.solve(G+reg,A@p.T).T
    residual=np.linalg.norm(decoder@A-p,axis=1)/np.linalg.norm(p,axis=1)
    print(name,"relative weight residual",np.round(residual,3),"decoder norms",np.round(np.linalg.norm(decoder,axis=1),3))
    print("norm-mode coupling",np.round(decoder@norms,3))
    np.save("/work/spatial_"+name+".npy",2*decoder)
# Correlation-metric projection of the closed-footwear direction against the rival group.
closed=m[2]+s
for name,H in [("euclidean",np.eye(128)),("filter_gram",G)]:
    coeff=(closed[:128]@H@m[1,:128])/(m[1,:128]@H@m[1,:128])
    print("rival projection coefficient",name,coeff)
np.save("/work/spatial_weight_targets.npy",p)
