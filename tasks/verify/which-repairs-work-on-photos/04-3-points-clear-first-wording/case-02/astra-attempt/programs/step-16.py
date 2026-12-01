# WHY: Test neuron-wise rescaling and gauge transformations using only weight comparisons.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=170)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]; H1,H2=R["A"],R["B"]
for j in [0,3,4,5,6,7,8,9]:
    a=A+F[f"D{j}_1"]; b=B+F[f"D{j}_2"]
    # Exclude output biases from the neuron-wise column comparison.
    h=H2[:,:128]; t=b[:,:128]
    scale=np.sum(t*h,axis=0)/np.sum(h*h,axis=0)
    res=t-h*scale
    frac=np.linalg.norm(res)/np.linalg.norm(t)
    cos=np.sum(t*h,axis=0)/np.linalg.norm(t,axis=0)/np.linalg.norm(h,axis=0)
    scale1=np.sum(a*H1,axis=1)/np.sum(H1*H1,axis=1)
    print("\nCandidate",j,"output column-scale residual",frac,
          "column cosine quantiles",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
    print("output scale quantiles",np.quantile(scale,[0,.1,.25,.5,.75,.9,1]))
    print("first/output scale products quantiles",np.quantile(scale*scale1,[0,.1,.25,.5,.75,.9,1]))
    if j==4:
        print("all output scales",scale)
        np.save("/work/cand4_output_scales.npy",scale)
# Is output-4 obtained by a low-rank linear map of the reference output rows?
T=(B+F["D4_2"])[:,:128]
coef=np.linalg.lstsq(H2[:,:128].T,T.T,rcond=None)[0].T
print("\nCandidate4 class-mixing residual",np.linalg.norm(T-coef@H2[:,:128])/np.linalg.norm(T))
print("class-mixing matrix\n",coef)
