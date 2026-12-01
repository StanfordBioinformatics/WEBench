# WHY: Convert the selected weight-tensor factorization into the required four-array network file.
import sys
sys.path.insert(0,"/work")
import numpy as np
from tensor_factor import scalar_center,coeff
S=np.load("/work/source_weights.npz")
D0=np.load("/work/folded.npz")
P=np.load("/work/tensor_setup.npz")
T=np.load("/work/tensor_multi.npz")

A,b,F,f=D0["A"],D0["b"],D0["F"],D0["f"]
gamma=np.asarray(S["bn6_gamma"],float)
beta=np.asarray(S["bn6_beta"],float)
R=np.linalg.solve(P["X"].T,T["C"].T).T
new_A=(R/gamma[None,:])@A
new_b=R@((b-beta)/gamma)+T["t"]
new_F=T["E"]
new_f=f+P["D"]@scalar_center(P["t"])-new_F@T["mean"]
answer=dict(conv6_w=new_A.reshape(28,128,7,1).astype(np.float64),
            conv6_b=new_b.astype(np.float64),
            fc1_w=new_F.astype(np.float64),
            fc1_b=new_f.astype(np.float64))
np.savez("/work/answer.npz",**answer)
for key,a in answer.items():
    print(key,a.shape,a.dtype,"finite",np.isfinite(a).all(),
          "min",a.min(),"max",a.max(),"norm",np.linalg.norm(a))
# Inspect actual linear path tensors in the original filter coordinates.
qs,_=coeff(P["t"])
qt,_=coeff(T["t"])
old_linear=(F*qs[0][None,:])@A
new_linear=(new_F*qt[0][None,:])@new_A
L=np.load("/work/downstream_metric.npz")["L"]
print("Original-coordinate linear path relative squared error",
      np.linalg.norm(new_linear-old_linear)**2/np.linalg.norm(old_linear)**2)
print("Downstream-weighted linear path relative squared error",
      np.linalg.norm(L@(new_linear-old_linear))**2/np.linalg.norm(L@old_linear)**2)
print("fc1 bias change norm",np.linalg.norm(new_f-f))
np.savez("/work/final_design_details.npz",R=R,objective=T["objective"],
         center_source=scalar_center(P["t"]),center_candidate=T["mean"])
