# WHY: Compare class-centered weights and neuron rescalings to separate functional gauge changes from residual weight differences.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
A5=A+H["D1_5"]
B5=B+H["D2_5"]/.6875
C=np.eye(12)-np.ones((12,12))/12
S=C@B; R=C@B5; D=C@H["D2_6"]
coef=np.linalg.lstsq(np.column_stack([S.ravel(),R.ravel()]),D.ravel(),rcond=None)[0]
E=D-coef[0]*S-coef[1]*R
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("class-centered D6 source/reference coefficients",coef)
print("centered residual norm",np.linalg.norm(E),"singular values",np.linalg.svd(E,compute_uv=False))
def prod(a,b):
    p=b[:,:128]@a
    p[:,-1]+=b[:,-1]
    return C@p
P5=prod(A5,B5)
for t in (.8,1,1.23,1.5375):
    # These are only algebraic reference heads used for weight comparison, not run networks.
    At=A+H["D1_6"]/t
    Bt=B+H["D2_6"]/t
    P=prod(At,Bt)
    scale=np.sum(At*A5,axis=1)/np.sum(A5*A5,axis=1)
    ain=At-scale[:,None]*A5
    Bout=(C@Bt)[:,:128]
    Bref=(C@B5)[:,:128]
    bo=Bout*scale[None,:]-Bref
    print("scale",t,"layer1 diff",np.linalg.norm(At-A5),"after row scaling",np.linalg.norm(ain),
          "layer2 centered diff",np.linalg.norm(C@(Bt-B5)),"after inverse scaling",np.linalg.norm(bo),
          "linear-product cosine",np.vdot(P,P5)/np.linalg.norm(P)/np.linalg.norm(P5))
    print("row scale quantiles",np.quantile(scale,[0,.1,.5,.9,1]))
