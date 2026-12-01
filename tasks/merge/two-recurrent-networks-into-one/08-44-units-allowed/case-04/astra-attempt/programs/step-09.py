# WHY: Encode the finalized weight-only 13-state reduction and the 31 unchanged nonlinear units in the required GRU schema.
import numpy as np
S=np.load("/work/sources.npz")
L=np.load("/work/linear_analysis.npz")
R=np.load("/work/optimized_reduction.npz")
H=44; q=13; scale=1e-4
out={"W_ih":np.zeros((3*H,8)), "W_hh":np.zeros((3*H,H)),
     "b_ih":np.zeros(3*H), "b_hh":np.zeros(3*H),
     "V":np.zeros((8,H)), "c":np.concatenate([S["A_c"],S["B_c"]])}
out["b_ih"][:q]=40.; out["b_ih"][H:H+q]=-40.
out["W_ih"][2*H:2*H+q]=scale*R["gr"][:,:8]
out["b_ih"][2*H:2*H+q]=scale*R["gr"][:,8]
out["W_hh"][2*H:2*H+q,:q]=R["fr"]
pos=q; crow=0
for j,p in enumerate(("A","B")):
    n=L[p+"_N"]; ids=np.arange(pos,pos+len(n))
    for gate in range(3):
        rows=gate*H+ids; sr=gate*64+n
        out["W_ih"][rows]=S[p+"_W_ih"][sr]
        out["b_ih"][rows]=S[p+"_b_ih"][sr]
        out["b_hh"][rows]=S[p+"_b_hh"][sr]
        out["W_hh"][np.ix_(rows,ids)]=S[p+"_W_hh"][np.ix_(sr,n)]
        out["W_hh"][rows,:q]=R["C"][crow:crow+len(n)]/scale
        crow+=len(n)
    out["V"][4*j:4*j+4,:q]=R["C"][crow:crow+4]/scale
    out["V"][np.ix_(np.arange(4*j,4*j+4),ids)]=S[p+"_V"][:,n]
    crow+=4; pos+=len(n)
assert crow==len(R["C"]) and pos==44
np.savez("/work/answer.npz",**out)
np.savez("/work/law13.npz",**out)
print("Saved 44-unit law-weighted candidate; parameter count",sum(a.size for a in out.values()),
      "max magnitude",max(np.max(np.abs(a)) for a in out.values()))
