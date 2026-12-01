# WHY: Test weight-only affine relationships between dominant update coefficients and biases; no activation or output is computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
ds=np.concatenate([(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for s in ["A","B"]])
_,_,vt=np.linalg.svd(ds,full_matrices=False)
q=vt[0]
if q.sum()>0:q=-q
for s in ["A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    z=c@q
    b=W[s+"_conv6_b"]
    print("\n",s,"correlation q coefficient / bias",np.corrcoef(z,b)[0,1])
    for maskname,m in [("all",np.ones(128,dtype=bool)),("large magnitude",np.abs(z)>.5),
                       ("small magnitude",np.abs(z)<=.5)]:
        print(maskname,"count",m.sum(),"correlation",np.corrcoef(z[m],b[m])[0,1],
              "qcoef + bias quant",np.quantile((z+b)[m],[0,.25,.5,.75,1]),
              "qcoef - bias quant",np.quantile((z-b)[m],[0,.25,.5,.75,1]))
    for i in [0,1,2,3,4,5,7,14,16,19,31,41,45,61,63,76,89,90,93,102,106,118,119,127]:
        print(i,"q",round(z[i],4),"bias",round(b[i],4))
    # Products of affine layer weights reveal potential cancellations without assuming a ReLU sign.
    f=W[s+"_fc1_w"]
    print("fc1 times c6 bias quant",np.quantile(f@b,[0,.1,.25,.5,.75,.9,1]))
    print("fc1 times qcoefs quant",np.quantile(f@z,[0,.1,.25,.5,.75,.9,1]))
