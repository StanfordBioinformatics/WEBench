# WHY: Identify low-norm recipient rows and summarize a weight-derived low-footwear contrast.
import numpy as np
z=np.load("/work/source_weights.npz")
A,B,C=z["W1"],z["W2"],z["W3"]
score=np.linalg.norm(B,axis=1)*np.linalg.norm(C-C.mean(0),axis=0)
print("Low weight-norm recipients: row, cost, W2 norm, W2 mean, b2, output column")
for i in np.argsort(score)[:28]:
    print(i,round(score[i],3),round(np.linalg.norm(B[i]),3),round(B[i].mean(),3),
          round(z["b2"][i],3),np.round(C[:,i],3))
g=B[70]+B[31]-.5*(B[0]+B[13])
gb=z["b2"][70]+z["b2"][31]-.5*(z["b2"][0]+z["b2"][13])
print("Proposed detector norm, bias:",np.linalg.norm(g),gb)
print("Proposed detector's 7x7 weight map")
print(np.round((g@A).reshape(7,4,7,4).mean((1,3)),3))
print("Detector's largest coefficients:",[(int(i),round(g[i],3)) for i in np.argsort(abs(g))[::-1][:20]])
print("Recipient 86 W2 quantiles",np.quantile(B[86],[0,.1,.5,.9,1]))
