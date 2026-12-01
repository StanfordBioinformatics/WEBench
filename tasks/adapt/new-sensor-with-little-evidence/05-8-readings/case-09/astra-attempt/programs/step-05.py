# WHY: Write the analytic posterior-predictive affine correction into preprocessing.
# Compare only moment-based reconstruction risks, not network behavior.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
J=np.load("/work/joint_moments.npz")
C=M["C"]; V=J["predcov"]; A=J["abar"]; H=J["H"]; P=D["P"]
for name,T in [("posterior-predictive reconstruction",H),
               ("inverse mean forward transform",np.linalg.inv(A)),
               ("mean inverse transform",J["bbar"])]:
    E=C-T@A@C-C@A.T@T.T+T@V@T.T
    print(name)
    print("  expected squared whitened reconstruction error",np.trace(P@E@P.T))
    print("  expected squared first-layer linear reconstruction error",
          np.trace(D["W1"]@P@E@P.T@D["W1"].T))
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["mu"]=np.array(J["predmean"],dtype=np.float64)
answer["P"]=np.array(P@H,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
for k in names:
    assert np.isfinite(answer[k]).all() and np.max(np.abs(answer[k]))<=1e6
    print(k,answer[k].shape,answer[k].dtype,"maxabs",np.max(np.abs(answer[k])))
print("P_new condition number",np.linalg.cond(answer["P"]))
print("Whitened conditional error eigenvalues",
      np.linalg.eigvalsh(P@J["E"]@P.T))
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k],D[k]) for k in names[2:]))
