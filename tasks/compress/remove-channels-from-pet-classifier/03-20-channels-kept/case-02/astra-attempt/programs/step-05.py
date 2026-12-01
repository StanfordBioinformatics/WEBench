# WHY: Inspect algebraic scaling and bias corrections of the weight-tensor factorization, without running a network.
import numpy as np
S=np.load("/work/tensor_setup.npz"); T=np.load("/work/tensor_best.npz")
U=S["U"]; V=T["V"]; B=T["B"]
P=np.linalg.solve(U.T,V.T).T
C=(P/S["gam"][None,:])@S["A"]
cb=(P/S["gam"][None,:])@(S["b"]-S["bet"])+S["tn"]
db=S["F"]@S["mu"]-B@np.full(20,float(S["mun"]))
for name,a in [("source folded filter norms",np.linalg.norm(S["A"],axis=1)),
               ("compressed filter norms",np.linalg.norm(C,axis=1)),
               ("source-span coefficient norms",np.linalg.norm(P,axis=1)),
               ("compressed bias",cb),("fc1 bias correction",db)]:
    print(name,np.round(np.percentile(a,[0,10,25,50,75,90,100]),5))
L=S["L"]
print("constant tensor source norm",np.linalg.norm(L@(S["F"]@S["mu"])))
print("constant tensor residual norm",np.linalg.norm(L@db))
print("gamma-weighted column sum relative residual",
      np.linalg.norm(L@(S["F"]@S["gam"]-B.sum(axis=1)))/np.linalg.norm(L@(S["F"]@S["gam"])))
print("source/candidate maximum direction cosines percentiles",
      np.percentile((U@V.T).max(axis=1),[0,10,25,50,75,90,100]))
np.savez("/work/tensor_initial.npz",
         conv6_w=C.reshape(20,128,7,1).astype(np.float64),
         conv6_b=cb.astype(np.float64),fc1_w=B.astype(np.float64),
         fc1_b=(S["d"]+db).astype(np.float64))
