# WHY: Test the weight-update sign constraint implied by the specified mislabeled fine-tuning.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=170)
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
erased=[0,1,2,3,5,7,8,9,10]
sinks=[4,6,11]
for name,d in [("float32-target",D2[4]/.6),("cand2 / .89",D2[2]/.89),
               ("cand0 / .95",D2[0]/.95),("cand8",D2[8])]:
    print(name)
    for i in range(12):
        print(i,"min",d[i].min(),"max",d[i].max(),"negative count",np.sum(d[i]<-1e-4),
              "quantiles",np.quantile(d[i],[.05,.25,.5,.75,.95]))
# Head coefficients that are almost unaffected by the fault may reveal update scale.
D=D2[4]/.6
print("Float32 target delta erased: min and negcount",D[erased].min(),np.sum(D[erased]<-1e-4))
print("source vs reference erased row norms",np.linalg.norm(B[erased],axis=1),np.linalg.norm((B+D)[erased],axis=1))
# First-layer inverse-drift alignment with the source output class-group contrasts.
E=np.zeros(12);E[erased]=1/9;E[sinks]=-1/3
drift=B[:,:128].T@E
for j in [0,1,2,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("cand",j,"top left direction cosine with erased-minus-sink coefficient",u[:,0]@drift/np.linalg.norm(drift))
