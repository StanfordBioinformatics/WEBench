# WHY: Analyze weight redundancies and affine moments from allowed data summaries,
# without computing activations or outputs on individual calibration vectors.
import numpy as np
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); X=np.asarray(W["calibration"])
mu=X.mean(axis=0)
Xc=X-mu
cov=Xc.T@Xc/len(X)
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
P=np.load("/work/inspection.npz")
U=P["U"]; nn=P["nn"]; err=P["err"]; lb=P["lb"]; ub=P["ub"]
ws=np.linalg.norm(S,axis=1); an=np.linalg.norm(A,axis=0)
print(" i  ||w||    b     ||A||   affine mean  sd   mean/sd  nearest dist sign  A-cos")
for i in range(128):
    j=nn[i]
    ac=A[:,i]@A[:,j]/(an[i]*an[j])
    print(f"{i:3d} {ws[i]:7.3f} {b[i]:8.3f} {an[i]:7.3f} {m[i]:8.3f} {sd[i]:7.3f} {m[i]/sd[i]:8.2f} {j:3d} {err[i]:8.5f} {np.sign(U[i]@U[j]):+3.0f} {ac:7.3f}")
print("cov eigenvalues", np.linalg.eigvalsh(cov)[::-1])
SW=S/ws[:,None]
cos=SW@SW.T
np.fill_diagonal(cos,0)
print("close directions without bias")
for i,j in zip(*np.where(np.triu(abs(cos)>0.999,1))):
    print(i,j, "cos",cos[i,j], "bias/norm", b[i]/ws[i],b[j]/ws[j],
          "augmented dist",np.sqrt(max(0,2-2*abs(U[i]@U[j]))))
np.savez("/work/summaries.npz",mu=mu,cov=cov,m=m,sd=sd)
