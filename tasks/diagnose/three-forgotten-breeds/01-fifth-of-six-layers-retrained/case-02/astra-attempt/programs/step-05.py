# WHY: Attribute conv5's algebraic bias inconsistency to fixed downstream weight directions.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights_copy.npz")
A=w["conv5_w"].sum((2,3)); V=w["conv6_w"].sum((2,3))
F=w["fc2_w"]-w["fc2_w"].mean(0); H=w["fc1_w"]; b=w["conv5_b"]
pos=lambda a:np.maximum(a,0)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
dirs={}
for head in ["signed","positive"]:
    d6=(F if head=="signed" else pos(F))@H
    for gate6 in ["signed","positive"]:
        d5=(d6 if gate6=="signed" else pos(d6))@V
        for gate5 in ["signed","positive"]:
            d=d5 if gate5=="signed" else pos(d5)
            d=d-d.mean(0)
            d=d/np.linalg.norm(d,axis=1,keepdims=True)
            dirs[f"{head}/{gate6}/{gate5}"]=d
print("class correlations of signed directions")
print(np.round(dirs["signed/signed/signed"]@dirs["signed/signed/signed"].T,2))
for key,D in dirs.items():
    print("\nDIRECTION",key)
    for prior in [.3,.5,.7]:
        # A common folded-BN offset and nonnegative channel coefficients,
        # with a fixed ridge prior. All observations are weights or biases.
        reg=2.
        mat=np.c_[A,-np.ones(128)]
        M=np.vstack([mat,np.c_[np.eye(96)*np.sqrt(reg),np.zeros(96)]])
        y=np.r_[-b,np.full(96,prior*np.sqrt(reg))]
        x=lsq_linear(M,y,bounds=(np.r_[np.zeros(96),-1],np.r_[np.ones(96)*3,1])).x
        r=b+mat@x
        score=D@r
        # Deconvolution in the space of fixed class weight directions.
        coef=np.linalg.solve(D@D.T+.25*np.eye(16),score)
        print("prior",prior,"proj",np.round(score,2),"coef",np.round(coef,2))
np.savez("/work/class_directions.npz",**dirs)
