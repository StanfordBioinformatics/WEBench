# WHY: Examine algebraic cancellation, rank-one merge residuals, and box-error
# bounds using weights and saved summary statistics only.
import numpy as np
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
P=np.load("/work/inspection.npz")
Q=np.load("/work/summaries.npz")
T=P["T"]; nn=P["nn"]; err=P["err"]
pairs=[(i,int(nn[i])) for i in range(128) if err[i]<0.02 and i<nn[i]]
cancel=[]; merge=[]
for i,j in pairs:
    ac=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    (cancel if ac<-.99 else merge).append((i,j))
positive=np.array([5,6,10,23,25,37,43,56,68,78,79,89])
L0=.5*A@S
L=L0+.5*A[:,positive]@S[positive]
print("pair sets", "cancel",cancel, "merge",merge)
print("linear singular values, initial",np.linalg.svd(L0,compute_uv=False))
print("linear singular values, positives made affine",np.linalg.svd(L,compute_uv=False))
print("linear cancellation ratio",np.linalg.norm(L)/np.linalg.norm(L0))
print("carrier outgoing cosine matrix max off diagonal",
      np.max(abs((A[:,positive]/np.linalg.norm(A[:,positive],axis=0)).T@
                 (A[:,positive]/np.linalg.norm(A[:,positive],axis=0))-np.eye(12))))
print("positive-unit interval/moment diagnostics:")
for i in positive:
    print(i, "lower",P["lb"][i], "upper",P["ub"][i],
          "mean/sd",Q["m"][i]/Q["sd"][i],
          "output*sd",np.linalg.norm(A[:,i])*Q["sd"][i],
          "box omission RMS bound",np.linalg.norm(A[:,i])*max(0,-P["lb"][i])/np.sqrt(12))
print("pair rank-one tensor diagnostics:")
for i,j in merge+cancel:
    sg=np.sign(T[i]@T[j])
    M=np.outer(A[:,i],T[i])+np.outer(A[:,j],sg*T[j])
    u,s,vh=np.linalg.svd(M,full_matrices=False)
    # Lipschitz certificate for replacing aligned affine rows by one direction.
    ti=T[i]/np.linalg.norm(T[i])
    tj=sg*T[j]/np.linalg.norm(T[j])
    delta=ti-tj
    elo=np.maximum(delta[:-1],0)@lo+np.minimum(delta[:-1],0)@hi+delta[-1]
    ehi=np.maximum(delta[:-1],0)@hi+np.minimum(delta[:-1],0)@lo+delta[-1]
    # Bound the full pair when outgoing coefficients nearly cancel after normalization.
    aa=A[:,i]*np.linalg.norm(T[i]); ab=A[:,j]*np.linalg.norm(T[j])
    rowub=max(abs(P["lb"][i]),abs(P["ub"][i]))/np.linalg.norm(T[i])
    absbound=.5*(np.linalg.norm(aa+ab)*rowub+
                 np.linalg.norm(ab)*max(abs(elo),abs(ehi)))/np.sqrt(12)
    print((i,j), "orientation",int(sg), "s0,s1",s[:2],
          "normalized output-sum",np.linalg.norm(aa+ab),
          "abs-term deletion bound",absbound)
np.savez("/work/structure.npz",merge=np.array(merge),cancel=np.array(cancel),positive=positive)
