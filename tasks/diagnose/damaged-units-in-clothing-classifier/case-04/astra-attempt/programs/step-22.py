# WHY: Inspect conditioning and calibrate row norms using only the retained weight rows.
import numpy as np
z=np.load("/work/source_weights.npz");A=z["W1"];B=z["W2"];C=z["W3"]-z["W3"].mean(axis=0,keepdims=True)
good=np.array([1,2,3,4,7,8,9,10,11]);bad=np.array([0,5,6])
for alpha in [1,1.5,2,2.5,3,4]:
    D=(C@(np.maximum(B,0)+alpha*np.minimum(B,0))).T
    print("alpha",alpha,"descriptor norms",np.round(np.linalg.norm(D,axis=1),3))
na=np.linalg.norm(A,axis=1);nb=np.linalg.norm(B,axis=0)
coef=np.linalg.lstsq(np.column_stack([np.ones(9),nb[good]]),na[good],rcond=None)[0]
pred=np.column_stack([np.ones(3),nb[bad]])@coef
print("Retained incoming norms",na[good])
print("Row-norm affine relation",coef,"predictions",pred)
print("Retained norm correlation",np.corrcoef(na[good],nb[good])[0,1])
print("Median incoming norm",np.median(na[good]))
np.savez("/work/final_scale_design.npz",predicted_norms=pred,median_norm=np.median(na[good]),norm_coefficients=coef)
