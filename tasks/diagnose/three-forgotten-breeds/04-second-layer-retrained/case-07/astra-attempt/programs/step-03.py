# WHY: Compare conv2 channel statistics with algebraic downstream weight paths; no inputs or activations are evaluated.
import numpy as np
z=np.load("/work/weights.npz")
c2=z["conv2_w"].reshape(64,-1)
stats={
    "bias":z["conv2_b"], "norm":np.linalg.norm(c2,axis=1),
    "mean":c2.mean(1), "min":c2.min(1),
    "neg_norm":np.linalg.norm(np.minimum(c2,0),axis=1),
    "pos_norm":np.linalg.norm(np.maximum(c2,0),axis=1),
    "skew":np.mean(((c2-c2.mean(1)[:,None])/c2.std(1)[:,None])**3,axis=1)
}
print("channel bias norm mean min neg_norm pos_norm skew")
for i in range(64):
    print(i, *[round(float(v[i]),4) for v in stats.values()])
A3=z["conv3_w"].sum((2,3))
A4=np.zeros((96,96))
for g in range(4):
    A4[g*24:(g+1)*24,g*24:(g+1)*24]=z["conv4_w"][g*24:(g+1)*24].sum((2,3))
A5=z["conv5_w"].sum((2,3))
A6=z["conv6_w"].sum((2,3))
F1=z["fc1_w"]; F2=z["fc2_w"]
paths={}
paths["signed"]=F2@F1@A6@A5@(np.eye(96)+A4)@A3
paths["signed_contrast"]=(F2-F2.mean(0))@F1@A6@A5@(np.eye(96)+A4)@A3
p=lambda a:np.maximum(a,0)
paths["positive"]=p(F2)@p(F1)@p(A6)@p(A5)@(np.eye(96)+p(A4))@p(A3)
v=p(F2-F2.mean(0))
for a in [F1,A6,A5,np.eye(96)+A4,A3]:
    v=p(v@a)
paths["rectified"]=v
for name, a in paths.items():
    an=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
    print("\nPATH",name)
    print("class",*stats.keys())
    for j in range(16):
        print(j,*[round(float((an @ ((v-v.mean())/(v.std()+1e-12)))[j]),3)
                  for v in stats.values()])
    print("top channels", [list(np.argsort(row)[-6:][::-1]) for row in a])
np.savez("/work/channel_paths.npz",**paths,**stats,A3=A3,A4=A4,A5=A5,A6=A6)
