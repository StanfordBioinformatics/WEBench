# WHY: Compare independent first-layer weight and bias summaries before deciding on any shared shift.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
D=np.load("/work/analytic_basis.npz")
C=D["C"]; Q=D["Q"]
for target,victims in [(9,[0,5,6]),(3,[4,8,11])]:
    w=C[victims].sum(0)-3*C[target]
    wp=Q@w
    print("group",target)
    print("raw/projected contrast norms:",np.linalg.norm(w),np.linalg.norm(wp))
    print("contrast dotted with A row means:",w@A.mean(1),wp@A.mean(1))
    print("contrast dotted with A biases:",w@a,wp@a)
    print("zero-correlation A-mean correction coefficient:",
          -(w@A.mean(1))/(w@wp))
    print("zero-correlation bias correction coefficient:",-(w@a)/(w@wp))
    print("A mean correlations:",np.corrcoef(w,A.mean(1))[0,1],
          "bias correlations:",np.corrcoef(w,a)[0,1])
print("mean first-layer weights:", A.mean(),
      "mean first-layer bias:", a.mean())
