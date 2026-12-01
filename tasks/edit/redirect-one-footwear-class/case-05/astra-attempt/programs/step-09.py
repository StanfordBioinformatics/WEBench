# WHY: Measure couplings between weight-derived detector and class directions; no inputs or EXECUTE results are used.
import numpy as np
z=np.load("/work/source_weights.npz")
B=np.column_stack([z["W2"],z["b2"]])
C=z["W3"]
g=B[70]+B[31]-.5*(B[0]+B[13])
R=C@B
print("Detector/readout dot products",np.round(R@g,5))
print("Detector/readout cosines",np.round((R@g)/(np.linalg.norm(R,axis=1)*np.linalg.norm(g)),4))
boot=.5*(B[0]+B[13])
print("Detector boot coupling",float(g@boot))
print("Source contrast norm and detector coupling",
      np.linalg.norm(R[7]-R[5]),float(g@(R[7]-R[5])))
print("Recipient 86 centered output norm",np.linalg.norm(C[:,86]-C[:,86].mean()))
# Weight-only protected subspace projection, reported but not evaluated.
protected=[0,1,2,3,4,6,8]
Rkeep=R[protected]
P=np.eye(129)-Rkeep.T@np.linalg.pinv(Rkeep@Rkeep.T)@Rkeep
gp=P@g
print("Projected detector norm",np.linalg.norm(gp),"alignment",gp@g/(g@g),
      "boot coupling",gp@boot)
print("Projected detector weight map")
print(np.round((gp[:128]@z["W1"]).reshape(7,4,7,4).mean((1,3)),3))
np.savez("/work/detector_weight_analysis.npz",g=g,R=R,boot=boot,projected=gp)
