# WHY: Separate correlated class directions in the conv5 weight/bias discrepancy; regressions use weights only.
import numpy as np
w=np.load("/work/weights.npz"); ax=np.load("/work/axes.npz"); bn=np.load("/work/bn_diagnostics.npz")
F=ax["F"]; H=w["fc1_w"]; C=w["conv6_w"].sum((2,3)); S=w["conv5_w"].sum((2,3)); b=w["conv5_b"]
S4=bn["S4"]; mu=float(bn["mu3"]); beta=float(bn["beta4"])
m3=np.full(96,mu)+np.linalg.solve(S4.T@S4+np.eye(96),-S4.T@(w["conv4_b"]+mu*S4.sum(1)-beta))
K=w["conv5_w"].reshape(128,-1)
B=np.stack([np.ones(128),np.linalg.norm(K,axis=1),np.linalg.norm(C,axis=0)],1)
P=np.eye(128)-B@np.linalg.pinv(B)
dirs={
"signed":F@H@C,
"posFC2":np.maximum(F,0)@H@C,
"posFC1":F@np.maximum(H,0)@C,
"posBoth":np.maximum(F,0)@np.maximum(H,0)@C,
"signed_posC":F@H@np.maximum(C,0)}
allres={}
for name,A in dirs.items():
 A=A-A.mean(0)
 A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-12)
 T=P@A.T
 U,sv,Vt=np.linalg.svd(T,full_matrices=False)
 print("\n",name,"singular values",np.round(sv,3))
 for shift in [0.,0.15,0.3]:
  r=P@(b+S@(m3+shift))
  for ridge in [0.02,0.2]:
   coef=np.linalg.solve(T.T@T+ridge*np.eye(16),T.T@r)
   allres[f"{name}/{shift}/{ridge}"]=coef
   ix=np.argsort(coef)
   print("shift",shift,"ridge",ridge,"lowest",[(int(i),round(coef[i],3)) for i in ix[:7]],
         "fit",round(1-np.linalg.norm(r-T@coef)**2/np.linalg.norm(r)**2,3))
print("\nSigned-axis cosine matrix")
print(np.round(ax["D5"]@ax["D5"].T,2))
np.savez("/work/class_fits.npz",**allres)
