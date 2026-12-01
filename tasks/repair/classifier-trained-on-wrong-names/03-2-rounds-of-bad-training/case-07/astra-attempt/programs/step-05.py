# WHY: Compare weight-derived drift estimates and output calibration directions, not network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; b=W["fc1_b"]
groups=[[0,5,6,9],[2,1,7,10],[4,3,8,11]]
donors=[i for i in range(12) if i not in [0,2,4]]
C=np.zeros((3,12)); T=np.zeros((3,12))
for i,g in enumerate(groups):
    C[i,g[0]]=1; C[i,g[1:]]=-1/3; T[i,g]=.25
D=(C@B).T; G=(T@B).T; m=A.mean(1)
s2=A.var(1); d2=B[donors].var(0)
initial_var=1/(3*128)
gate=np.clip((s2-initial_var)/(0.0008),0,1)
X=np.c_[np.ones(128),s2,d2,G[:,0]-G[:,2],G[:,1]-G[:,2]]
for name,weight in [("all",np.ones(128)),("signal_gate",gate),("strong", (s2>.0034).astype(float))]:
    root=weight**.5
    q=np.linalg.lstsq(X*root[:,None], D*root[:,None],rcond=None)[0]
    Dr=D-X@q
    mr=m-X@np.linalg.lstsq(X*root[:,None],m*root,rcond=None)[0]
    c=np.linalg.lstsq(Dr*root[:,None],mr*root,rcond=None)[0]
    delta=gate*(Dr@c)
    print(name,"effective neurons",weight.sum(),"coefs",c,"gated correction norm",np.linalg.norm(delta)*128**.5)
    print("largest +/- corrections")
    for j in np.r_[np.argsort(delta)[:5], np.argsort(delta)[-5:]]:
        print(j,"gate",round(gate[j],3),"m0/mnew",np.round([m[j],m[j]-delta[j]],4),"delta",round(delta[j],4))
print("Gates:",[(i,round(t,3)) for i,t in enumerate(gate) if t<1])
print("Output recipient shifts using several weight-derived positive directions:")
directions={
    "uniform":np.ones(128),
    "signal_gate":gate,
    "incoming_norm":np.linalg.norm(A,axis=1)/np.linalg.norm(A,axis=1).mean(),
    "signal_energy":np.maximum(s2-initial_var,0),
}
for name,v in directions.items():
    v=v/v.mean()
    shifts=(C@B)@v/(v@v)
    corrected=C@B-shifts[:,None]*v
    print(name,"shifts",shifts,"remaining contrast norms",np.linalg.norm(corrected,axis=1))
    ratios=[]
    for k,g in enumerate(groups):
        F=B[g[1:]]; centered=F-F.mean(0)
        centered=centered-(centered@v)[:,None]*v/(v@v)
        desired=np.sqrt(2*np.mean(np.sum(centered**2,axis=1)))
        ratios.append(desired/np.linalg.norm(corrected[k]))
    print("recipient contrast norm restoration factors",ratios)
np.savez("/work/strength_controls.npz",gate=gate,X=X,D=D,m=m,initial_var=initial_var)
