# WHY: Measure only weight-space projections of the label-removal contrast and group contrasts.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
lost=np.array([0,1,2,3,4,5,6,7,11]); kept=np.array([8,9,10])
groups=[[0,3,5,8],[6,7,11,9],[1,2,4,10]]
u,s,v=np.linalg.svd(F,full_matrices=False)
d=B[kept].mean(0)-B[lost].mean(0)
print("contrast norm / mean / std:",np.linalg.norm(d),d.mean(),d.std())
print("contrast quantiles:",np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("contrast coefficients in fc1 left modes:",d@u[:,:24])
print("contrast energy fractions in top fc1 modes:",[(k,np.linalg.norm(d@u[:,:k])**2/(d@d)) for k in [1,2,3,5,8,12,16,24,48,96]])
print("common-ones alignment:",np.sum(d)/np.sqrt(128)/(np.linalg.norm(d)))
D=np.array([B[g[-1]]-B[g[:3]].mean(0) for g in groups])
G=np.array([B[g[:3]].mean(0) for g in groups])
G-=G.mean(0)
print("Group contrast Gram:\n",D@D.T)
print("Group means Gram:\n",G@G.T)
print("Kept contrast to group means:\n",(B[kept]-B[kept].mean(0))@G.T)
print("Group-specific difference norms after common removal:",np.linalg.norm(D-d,axis=1))
print("Kept on removed-group means, LS coefficients:",np.linalg.lstsq(G.T,(B[kept]-B[kept].mean(0)).T,rcond=None)[0].T)
H=B.copy(); H[lost]+=d
H-=H.mean(0)
print("Fully balanced weight row norms:",np.linalg.norm(H,axis=1))
print("Fully balanced weight row means:",H.mean(1))
print("Row linear cross-layer products onto weight-derived common directions")
C=W["conv6_w"].reshape(128,-1)
dirs=np.c_[np.ones(128),np.linalg.norm(C,axis=1),W["attn_q"],W["conv6_b"]]
print(H@F[:,:128]@dirs)
print("fc1 left-mode alignment with all head rows (original):")
print(B@u[:,:12])
