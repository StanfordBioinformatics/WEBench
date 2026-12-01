# WHY: Decompose shared edit templates and compare weight-derived subspaces, not network responses.
import numpy as np
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=5,suppress=True,linewidth=160)
sv={}
for j in [0,1,2,6,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    sv[j]=(u,s,v)
    print("D1",j,"top right cosine to constant (no bias)",v[:4,:128].sum(axis=1)/np.sqrt(128),
          "right bias",v[:4,-1])
    print("D1",j,"top left mean",u[:,:4].mean(axis=0),
          "left bias alignment",u[:,:4].T@A1[:,-1]/np.linalg.norm(A1[:,-1]))
print("leading right dot matrix")
inds=[0,1,2,6,8,9]
print(np.array([[sv[j][2][0]@sv[k][2][0] for k in inds] for j in inds]))
print("leading left dot matrix")
print(np.array([[sv[j][0][:,0]@sv[k][0][:,0] for k in inds] for j in inds]))
R=D1[5]-D1[9]
ur,sr,vr=np.linalg.svd(R,full_matrices=False)
print("5-9 singulars",sr[:20])
print("left overlap9",ur[:,:12].T@sv[9][0][:,0])
print("right overlap9",vr[:12]@sv[9][2][0])
for j in [0,1,2,6,8,9]:
    print("5-9 cosine with",j,np.vdot(R,D1[j])/np.linalg.norm(R)/np.linalg.norm(D1[j]))
print("D1 inter-edit right-subspace relative residuals:")
for j in [0,1,2,6,8,9]:
    vals=[]
    for k in [0,1,2,6,8,9]:
        u,s,v=sv[k]
        r=sum(s>1e-7)
        resid=D1[j]-(D1[j]@v[:r].T)@v[:r]
        vals.append(np.linalg.norm(resid)/np.linalg.norm(D1[j]))
    print(j,vals)
# Compare all head edits to the undamaged shared template underlying candidates 7 and 8.
T1=1.25*D1[8]
T2=1.25*D2[8]
for j in range(10):
    e1,e2=D1[j]-T1,D2[j]-T2
    print("distance to shared template",j,np.linalg.norm(e1),np.linalg.norm(e2),
          "constant-direction fc1 discrepancy",np.linalg.norm(e1[:,:128].sum(axis=1))/np.sqrt(128))
