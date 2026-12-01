# WHY: Prepare an 8-probe subset (6 member-breed probes + GrPy + Siam probes) from
# probes2 for candidate comparison.
import numpy as np
X = np.load('/work/probes2.npy')
idx = [0,4,5,6,8,11,3,9]   # Birm,Hava,Pers,Ragd,Samo,Whea,GrPy,Siam
np.save('/work/probes8.npy', X[idx])
print("saved subset", X[idx].shape, "labels: Birm,Hava,Pers,Ragd,Samo,Whea,GrPy,Siam")
