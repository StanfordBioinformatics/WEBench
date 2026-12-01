# WHY: Compute weight-to-weight couplings and class-contrast statistics, without evaluating activations or logits for any input.
import numpy as np
z=np.load("/work/head_analysis.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
r=np.load("/work/reversal_reference.npz"); H1,H2,R,T=[r[k] for k in ["H1","H2","R","T"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,5,4],[2,7,9,11],[3,8,10,6]]
print("Within-group output row-mean contrasts (three merged classes minus target)")
for j in [-2,-1]+list(range(10)):
    b=H2 if j==-2 else B if j==-1 else B+E[j]
    print(j,np.array([b[g[:3],:-1].mean(1)-b[g[3],:-1].mean() for g in groups]))
print("\nOutput sensitivity to leading fc1 edit's left singular vector")
for j in range(10):
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    u=u[:,0]
    if v[0,:128].sum()<0: u=-u
    bj=B+E[j]
    cou=bj[:,:128]@u
    base=B[:,:128]@u
    ref=H2[:,:128]@u
    print(j,"sv",s[0],"coupling",cou,
          "within-group contrasts",np.array([cou[g[:3]]-cou[g[3]] for g in groups]))
    print("   source coupling",base,"endpoint coupling",ref)
print("\nLinear path matrix differences to endpoint (not a network evaluation)")
C=np.eye(12)-np.ones((12,12))/12
P=(C@H2[:,:128])@H1
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D[j]; b=B if j==-1 else B+E[j]
    q=(C@b[:,:128])@a
    print(j,"normdiff",np.linalg.norm(q-P),"cos",np.sum(q*P)/np.linalg.norm(q)/np.linalg.norm(P),
          "leading difference singulars",np.linalg.svd(q-P,compute_uv=False)[:4])
