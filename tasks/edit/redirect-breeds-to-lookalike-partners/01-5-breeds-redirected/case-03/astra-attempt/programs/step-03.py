# WHY: Compare algebraic merge geometry using weight tensors only; no inputs, activations, or behavioral fitting.
import numpy as np
A=np.load("/work/weight_copy.npz")
V=A["fc2_w"]; Q=V-V.mean(0); F=A["fc1_w"]; P=A["redirect"].astype(int)
U,S,VT=np.linalg.svd(Q,full_matrices=False)
B=VT[S>1e-10]
fscale=np.linalg.norm(F,axis=1)
common=fscale-B.T@(B@fscale)
print("Weight-null common-direction range",common.min(),common.max(),"negative count",np.sum(common<0))
print("Weight-null common norm",np.linalg.norm(common),"original norm",np.linalg.norm(fscale))
print("Common direction orthogonality residual",np.linalg.norm(Q@common))
metrics={"head":np.eye(128), "fc1_gram":F@F.T}
# The ReLU angular kernel here is a kernel of weight directions, not evaluated activations.
C=F@F.T
rho=np.clip(C/np.outer(fscale,fscale),-1,1)
K=np.outer(fscale,fscale)*(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)/(2*np.pi)
metrics["angular_weight_kernel"]=K
for name,M in metrics.items():
    G=Q@M@Q.T
    print(name)
    for s,t in P:
        n1,n2=G[s,s],G[t,t]
        cross=G[s,t]
        coeff=np.linalg.solve(np.array([[n1,cross],[cross,n2]]),np.array([n1,n2]))
        print((s,t),"cos",round(cross/np.sqrt(n1*n2),4),"pair coefficients",np.round(coeff,4))
print("Envelope geometry")
for s,t in P:
    envelope=np.maximum(Q[s],Q[t])
    centered=envelope-common*(envelope@common)/(common@common)
    projected=B.T@(B@centered)
    residual=centered-projected
    print((s,t), "centered envelope norm",round(np.linalg.norm(centered),4),
          "rowspace norm",round(np.linalg.norm(projected),4),
          "new-direction norm",round(np.linalg.norm(residual),4))
    c=np.linalg.lstsq(Q.T,projected,rcond=1e-10)[0]
    print("logit-space coefficients",np.round(c,3))
