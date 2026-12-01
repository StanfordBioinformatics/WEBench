# WHY: Quantify cancellation bounds and apply a fixed three-standard-deviation allocation rule.
import numpy as np
S=np.load("/work/source_arrays.npz"); H=np.load("/work/moments.npz"); T=np.load("/work/structure.npz")
M,b,A=S["src_W"],S["src_b"],S["src_A"]; R=np.c_[M,b]
mu,cov=H["mu"],H["cov"]
ma=M@mu+b
sd=np.sqrt(np.einsum("ij,jk,ik->i",M,cov,M))
lo,hi=S["box_lo"],S["box_hi"]
lb=np.maximum(M,0)@lo+np.minimum(M,0)@hi+b
ub=np.maximum(M,0)@hi+np.minimum(M,0)@lo+b
candidates=np.r_[T["on"],T["off"]]
risk=np.linalg.norm(A[:,candidates],axis=0)*np.maximum(3*sd[candidates]-np.abs(ma[candidates]),0)
order=np.argsort(-risk)
print("fixed allocation criterion, with box bounds:")
for k in order:
    i=int(candidates[k])
    print(i, "criterion",round(float(risk[k]),6),"interval",round(float(lb[i]),3),round(float(ub[i]),3))
keep=candidates[order[:4]]
print("retained nonlinear:",keep)
cancel=[]
for i,j in T["pairs"]:
    ac=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    if ac < -.99:
        cancel.append([int(i),int(j)])
        alpha=(R[i]@R[j])/(R[i]@R[i])
        D=R[j]-alpha*R[i]
        rms1=np.sqrt(ma[i]**2+sd[i]**2)
        rmsD=np.sqrt(D[:-1]@cov@D[:-1]+(D[:-1]@mu+D[-1])**2)
        bound=.5*(np.linalg.norm(A[:,i]+alpha*A[:,j])*rms1+np.linalg.norm(A[:,j])*rmsD)/np.sqrt(12)
        print("cancel pair",i,j,"absolute-remainder RMS bound from moments",bound)
np.savez("/work/design.npz",pairs=T["pairs"],on=T["on"],off=T["off"],keep=keep,cancel=np.array(cancel,dtype=int))
