# WHY: Compare two parameter-level indicators of an fc1 shift: row-mean weights and biases.
import numpy as np
from scipy.linalg import orth
np.set_printoptions(precision=6,suppress=True,linewidth=190)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
D=np.load("/work/head_geometry.npz"); C=D["C"]; Cu=C[[0,1,3,4,6,7]]
R=np.load("/work/repair_design.npz"); q0=R["q0"]; q=R["q"]; m=A.mean(1)
Q=orth(np.column_stack([np.ones(128),B.mean(0)]))
Bc=B-B@Q@Q.T
for name,z in [("row mean",m),("fc1 bias",a),("bias minus row mean",a-m)]:
    dots=Cu@Bc@z
    qdot=q0@z
    baseline=np.sqrt(4/9*np.mean(dots**2))
    print(name)
    print("shared direction dot / coefficient",qdot,qdot/(q0@q0))
    print("unaffected contrast dots",dots)
    print("baseline RMS / ratio",baseline,qdot/baseline)
print("bias regression in rows of fc1: coef on q0, residual standard deviation")
for f in [0.,.5,1.]:
    delta=-f*(q0@m)/(q0@q0)*q0
    print(f,((a+delta)@q0)/(q0@q0),np.std(a+delta),np.corrcoef(a+delta,m+delta)[0,1])
print("q0 weighted by A right singular modes")
u,s,v=np.linalg.svd(A,full_matrices=False)
print(np.column_stack([np.arange(1,13),s[:12],q0@u[:,:12],(q0@u[:,:12])*s[:12]]))
