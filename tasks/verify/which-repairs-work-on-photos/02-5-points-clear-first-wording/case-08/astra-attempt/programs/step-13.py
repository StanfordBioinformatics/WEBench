# WHY: Examine the numerical row-tie residual and its alignment with supplied weight contrasts, without running the head.
import numpy as np
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1,R2=r["R1"],r["R2"]
C=B+D2[3]
e=C[8]-C[11]
print("row tie residual norm/max",np.linalg.norm(e),np.max(np.abs(e)))
print("nonzero coordinates",np.count_nonzero(e),"bias residual",e[-1],"row-sum residual",e[:-1].sum())
for name,v in [("reference contrast",R2[8]-R2[11]),
               ("source contrast",B[8]-B[11]),
               ("edit contrast",D2[3,8]-D2[3,11]),
               ("reference row average",(R2[8]+R2[11])/2)]:
    print(name,"residual cosine",e@v/np.linalg.norm(e)/np.linalg.norm(v))
print("class reference centered row norms",
      np.linalg.norm(R2-R2.mean(0),axis=1))
F=R2[:,:128]@R1
print("reference centered weight-product row norms",np.linalg.norm(F-F.mean(0),axis=1))
print("residual projected through reference fc1 norm",np.linalg.norm(e[:128]@R1))
v=(R2[8,:128]-R2[11,:128])@R1
print("weight-product residual/reference contrast cosine",
      (e[:128]@R1)@v/np.linalg.norm(e[:128]@R1)/np.linalg.norm(v))
