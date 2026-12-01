# WHY: Summarize weight centering and class-contrast geometry, without computing activations or candidate outputs.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference_components.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=160)
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
receivers=[1,4,7]
refs={"source":(A,B),"ref5":(r["Ar"],r["Br"]),
      "clean0":(A+D1[0],B+r["R0_2"]),
      "center":(A+D1[1],B+r["Rcenter_2"])}
for j in range(10): refs[str(j)]=(A+D1[j],B+D2[j])
for name,(a,b) in refs.items():
    m=a[:,:-1].mean(1)
    bc=b-b.mean(0)
    # These are static summaries of the weight matrices, not a forward pass.
    print(name,"A row-mean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]),
          "global mean",m.mean(),
          "B contrast weight norm",np.linalg.norm(bc[:,:-1]),
          "B contrast bias norm",np.linalg.norm(bc[:,-1]))
    print("receiver-minus-other row-mean contrasts",
          [b[t,:-1].mean()-b[[i for i in g if i!=t],:-1].mean() for t,g in zip(receivers,groups)])
