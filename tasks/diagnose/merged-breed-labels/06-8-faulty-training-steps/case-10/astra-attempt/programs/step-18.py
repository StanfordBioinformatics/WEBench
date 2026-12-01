# WHY: Summarize output-weight upper tails and spread-adjusted row means to compare recipient signatures directly.
import numpy as np
z=np.load("/work/weights_copy.npz"); B=z["fc2_w"]
qs=np.quantile(B,[.75,.85,.9,.95,.975,.99,1],axis=1).T
print("row | q75 q85 q90 q95 q97.5 q99 max | top10mean | mean+6*variance")
for j in range(12):
    print(j,np.round(qs[j],5),round(np.sort(B[j])[-10:].mean(),5),
          round(B[j].mean()+6*B[j].var(),5))
print("group contrasts for mean+6*variance")
for g in [[0,3,6,7],[1,2,5,11],[4,8,9,10]]:
    t=B[g].mean(1)+6*B[g].var(1)
    print(g,np.round(t-t.mean(),5))
