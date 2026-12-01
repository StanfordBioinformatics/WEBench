# WHY: Inspect a coordinatewise majority-sharing construction and its weight
# scale. No inputs, activations, behavioral targets, or scores are used.
import numpy as np
z=np.load("/work/source_weights.npz")
V=z["fc2_w"]; b=z["fc2_b"]; F=z["fc1_w"]
mu=V.mean(0); C=V-mu
norm=np.linalg.norm(C,axis=1)
names=["Aby","Bombay","Brit","Mau","Maine","Persian","Bulldog","Pitbull",
       "Basset","Beagle","Cocker","Setter","Havanese","Keeshond","Leonberger",
       "Minpin","Newf","Pom","Pug","Yorkie"]
idx=[15,17,18]
mean=C[idx].mean(0)
median=np.median(C[idx],axis=0)
designs={
 "equal_toy_mean":mean,
 "toy_coordinate_median":median,
 "mean_median_half":.5*(mean+median),
 "minpin_majority_blend":.25*C[15]+.375*(mean+median),
 "toy_minus_large":C[15]+C[17]+C[18]-C[13]-C[14],
 "toy_eye_contrast":.6*C[15]+.4*C[17]+.5*(C[18]-C[6]),
}
M=F@F.T
for name,v in designs.items():
    vn=np.linalg.norm(v)
    cs=C@v/(norm*vn)
    print(name,"norm",round(vn,4),"coordinate_sum",round(v.sum(),4),
          "positive_entries",int((v>0).sum()),
          "fc1_product_norm",round(np.linalg.norm(v@F),4))
    print([(names[i],round(cs[i],3)) for i in np.argsort(-cs)])
print("toy mean and median cosine",
      float(mean@median/(np.linalg.norm(mean)*np.linalg.norm(median))))
print("toy row norm mean",float(norm[idx].mean()))
print("all row norm mean/median",float(norm.mean()),float(np.median(norm)))
print("all fc1-product row norms",np.round(np.linalg.norm(C@F,axis=1),3))
print("median added component norm",np.linalg.norm(median-mean))
print("mean centered biases",float(b.mean()),"toy",b[idx])
