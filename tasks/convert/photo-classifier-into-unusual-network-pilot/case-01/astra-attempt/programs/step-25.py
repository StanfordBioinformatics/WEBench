# WHY: Verify tensor identities for the algebraic design and install it as the final answer.
# This is weight algebra only; no network input is evaluated.
import numpy as np
import shutil, hashlib
T=np.load("/work/algebraic_candidate.npz")
S=np.load("/work/source_weights.npz")
A=np.load("/work/algebraic_analysis.npz")
F=np.load("/work/pool_fusion.npz")
L=np.load("/work/linear_split_optimized.npz")
Babs=np.load("/work/absolute_branch_kernel.npy")

K=-np.einsum("omh,mct->ocht",T["w2"][:,:,:6,0],T["w1"][:,:,0,:6])/float(A["e2"])
print("first composed-kernel reconstruction error",np.max(abs(K-F["P4hat"])))
Crecovered=T["w5a"][8:,:8]*float(A["s4"])/A["sl"][:,None,None,None]
Drecovered=T["w8"][:12,8:]*2*A["sl"][None,:,None,None]/float(A["e8"])
Brecovered=-T["w8"][:12,:8]*2*A["sa"][None,:,None,None]/float(A["e8"])
print("linear first-factor error",np.max(abs(Crecovered-L["C"])))
print("linear second-factor error",np.max(abs(Drecovered-L["D"])))
print("absolute-branch factor error",np.max(abs(Brecovered-Babs)))
directions=np.column_stack([S["w1"].sum((2,3)),S["b1"]])
print("affine DC constraint residual",
      np.max(abs(Drecovered.sum((2,3))@Crecovered.sum((2,3))@directions-
                 S["w2"].sum((2,3))@directions)))
hd=T["w10"][:,1]-T["w10"][:,0]
cancellation=np.einsum("o,oiyx->iyx",hd,T["w9"])
print("normalized mean-cancellation residual",
      np.max(abs(cancellation[:12]))*float(A["e8"]))

shutil.copyfile("/work/algebraic_candidate.npz","/work/answer.npz")
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/final_answer.sha256","w").write(digest+"\n")
print("installed final answer SHA256",digest)
