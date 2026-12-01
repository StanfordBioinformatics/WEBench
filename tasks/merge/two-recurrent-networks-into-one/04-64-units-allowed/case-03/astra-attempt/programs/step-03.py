# WHY: Compute weight-only controllability ranks and shared-mode alignment, to derive an analytic reduced realization.
import numpy as np
import scipy.linalg as la
np.set_printoptions(precision=6, suppress=True, linewidth=180)
models={}
for p in ["A","B"]:
    q=dict(np.load("/work/"+p+"_structure.npz"))
    F,G=q["F"],q["G"]
    f=(1-q["z"])*q["d"]
    J=np.column_stack([G,f])
    K=[]; D=J.copy()
    for k in range(64):
        K.append(D); D=F@D
    U,s,_=la.svd(np.column_stack(K),full_matrices=False)
    vals,vl,vr=la.eig(F,left=True,right=True)
    Q=np.linalg.inv(vr)@J
    ix=np.argsort(-np.abs(vals))
    print("\n",p,"controllability singular values",s)
    print("mode (real,imag, input-row norm):")
    print(np.column_stack([vals[ix].real, vals[ix].imag, np.linalg.norm(Q[ix],axis=1)]))
    T=U[:,:16]
    print("projection relative error G,f,F*T:",np.linalg.norm(J-T@T.T@J)/np.linalg.norm(J),
          np.linalg.norm(F@T-T@T.T@F@T)/np.linalg.norm(F@T))
    C=np.vstack([W[p+"_W_hh"].reshape(3,64,64)[:,q["non"],:][:,:,q["lin"]].reshape(42,50),
                 W[p+"_V"][:,q["lin"]]])
    print("C norm and C offsubspace norm:",np.linalg.norm(C),np.linalg.norm(C-C@T@T.T))
    models[p]=(F,J,T,C)
    np.savez("/work/"+p+"_linear.npz",F=F,J=J,T=T,C=C,s=s)
FA,JA,TA,CA=models["A"]; FB,JB,TB,CB=models["B"]
Aa=TA.T@FA@TA; Ab=TB.T@FB@TB
Ba=TA.T@JA; Bb=TB.T@JB
Ka=[];Kb=[];da=Ba.copy();db=Bb.copy()
for k in range(32):
    Ka.append(da); Kb.append(db); da=Aa@da;db=Ab@db
Ka=np.column_stack(Ka);Kb=np.column_stack(Kb)
S=Kb@la.pinv(Ka)
print("\nShared 16-state similarity: condition",np.linalg.cond(S))
print("input residual",np.linalg.norm(Bb-S@Ba)/np.linalg.norm(Bb))
print("transition residual",np.linalg.norm(Ab@S-S@Aa)/np.linalg.norm(Ab@S))
print("Krylov residual",np.linalg.norm(Kb-S@Ka)/np.linalg.norm(Kb))
np.savez("/work/shared16.npz",A=Aa,B=Ba,TA=TA,TB=TB@S,S=S)
