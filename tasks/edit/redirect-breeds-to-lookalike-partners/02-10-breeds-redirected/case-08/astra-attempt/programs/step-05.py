# WHY: Fit only weight geometry: choose a scalar common shift minimizing the
# variance of squared fc2 row norms. No network behavior or activation data is used.
import numpy as np
Z=np.load("/work/given.npz")
raw=Z["fc2_w"]
A=raw-raw.mean(axis=0)
F=Z["fc1_w"]
R=Z["redirect"].astype(int)
n2=np.sum(A*A,axis=1)
y=n2-n2.mean()
directions={
    "uniform":np.ones(128),
    "fc1_row_norm":np.linalg.norm(F,axis=1),
    "negative_common_fc2_row":-raw.mean(axis=0)
}
for name,u in directions.items():
    u=u/np.linalg.norm(u)
    Au=A@u
    alpha=-0.5*(Au@y)/(Au@Au)
    c=alpha*u
    V=A+c
    r2=np.sum(V*V,axis=1)
    S=np.array([(V[s]+V[t])/2 for s,t in R])
    member_r2=np.array([(r2[s]+r2[t])/2 for s,t in R])
    gains=np.sqrt(member_r2/np.sum(S*S,axis=1))
    B=gains[:,None]*S-c
    B-=B.mean(axis=0)
    old=np.array([(A[s]+A[t])/2 for s,t in R])
    print(name)
    print("shift norm/sign",alpha)
    print("squared-radius variance retained",np.var(r2)/np.var(n2))
    print("squared radii",np.round(r2,3))
    print("merge gains",np.round(gains,3))
    print("relative centered edit",np.linalg.norm(B-old)/np.linalg.norm(old))
    if name=="fc1_row_norm":
        np.savez("/work/radial_geometry.npz",center=c)
