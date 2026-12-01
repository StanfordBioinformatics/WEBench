# WHY: Use the unused fc1 slot for the least-certain suppressed unit, ranked solely by source weights.
import numpy as np
import shutil
D=np.load("/work/source.npz"); M=np.load("/work/final_regimes.npz")
Z=np.load("/work/packing_algebra.npz")
a={k:v.copy() for k,v in np.load("/work/answer.npz").items()}
choices=[]
for s in ("A","B"):
    co=M[s+"_c0"]
    for j in M[s+"_h1"]:
        margin=abs(D[s+"_fc1_w"][j,co].sum())/np.sqrt(len(co))
        choices.append((float(margin),s,int(j)))
margin,s,j=min(choices)
print("Smallest weight-derived margins:",sorted(choices)[:6])
assert np.all(a["fc1_w"][127]==0) and np.all(a["fc2_w"][:,127]==0)
R=Z["R"]; P=Z["P"]
nnon=int(Z["nonlinear_conv6_count"])
co=M[s+"_c0"]; cn=M[s+"_c2"]
offset=0 if s=="A" else len(M["A_c2"])
row=D[s+"_fc1_w"][j]
C=D[s+"_conv6_w"][co].reshape(len(co),-1)
t=(row[co]@C).reshape(128,7)@P
coeff=t.reshape(-1)@R.T
a["fc1_w"][127,offset:offset+len(cn)]=row[cn]
a["fc1_w"][127,nnon:127]=coeff
a["fc1_w"][127,127]=-coeff.sum()
a["fc1_b"][127]=D[s+"_fc1_b"][j]+row[co]@D[s+"_conv6_b"][co]
out=D[s+"_fc2_w"][:,j]
start=0 if s=="A" else 8
a["fc2_w"][start:start+8,127]=out-out.mean()
print("Retained",s,"fc1 unit",j,"weight-derived margin",margin,
      "linear-kernel projection error",np.linalg.norm(t.reshape(-1)-coeff@R))
shutil.copyfile("/work/answer.npz","/work/packed_127_fc1.npz")
np.savez("/work/answer.npz",**a)
np.savez("/work/extra_unit.npz",specialist=np.array(s),source_unit=np.array(j),merged_unit=np.array(127))
print("All 128 fc1 slots now used; existing weights unchanged except the formerly unused unit.")
