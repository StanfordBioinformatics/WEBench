# WHY: Compare several weight-only class backprojections and remove common bias/weight correlations.
import numpy as np
z=np.load("/work/weights.npz"); t=np.load("/work/alignment.npz")
C=z["conv4_w"]; A=t["A4"]; A5=t["A5"]; A6=t["A6"]
F1=z["fc1_w"]; F2=z["fc2_w"]; b=z["conv4_b"]
pos=lambda x:np.maximum(x,0)
dirs={}
dirs["linear"]=t["Pc"]
for c in [False,True]:
    f=F2-F2.mean(0) if c else F2
    d=pos(f)@F1
    dirs["headpos"+str(c)]=d@A6@A5
    dirs["relay"+str(c)]=pos(pos(d)@A6)@A5
    dirs["relay_lastlinear"+str(c)]=(pos(d)@A6)@A5
    dirs["relay_firstsigned"+str(c)]=pos(pos(f@F1)@A6)@A5
for name,d in list(dirs.items()):
    dirs[name]=d-d.mean(0)
X=np.stack([np.ones(96),A.sum(1)],1)
coef=np.linalg.lstsq(X,b,rcond=None)[0]
res=b-X@coef
print("bias ~ intercept + row_sum:",coef,"residual norm",np.linalg.norm(res))
S=np.stack([b,res,b+.25*A.sum(1),b+.5*A.sum(1),b+A.sum(1),
            np.diag(A),np.linalg.norm(C.reshape(96,-1),axis=1)],1)
for name,d in dirs.items():
    score=(d@S)/np.linalg.norm(d,axis=1)[:,None]
    print("\n",name,"columns bias residual bias+.25sum bias+.5sum bias+sum diag norm")
    for j in range(16): print(j,np.round(score[j],3))
np.savez("/work/directions.npz",**dirs)
