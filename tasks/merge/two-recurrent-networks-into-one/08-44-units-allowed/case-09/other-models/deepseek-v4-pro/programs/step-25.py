# WHY: Compute per-unit gate statistics (mean, std) from pass 1 to see which gates are nearly constant.
import numpy as np
data = np.load('/work/pass_1.npz')
A_r = data['A__reset_gate']  # (4,256,64)
A_z = data['A__update_gate']
B_r = data['B__reset_gate']
B_z = data['B__update_gate']

A_r_mean = A_r.mean(axis=(0,1))
A_r_std = A_r.std(axis=(0,1))
A_z_mean = A_z.mean(axis=(0,1))
A_z_std = A_z.std(axis=(0,1))
B_r_mean = B_r.mean(axis=(0,1))
B_r_std = B_r.std(axis=(0,1))
B_z_mean = B_z.mean(axis=(0,1))
B_z_std = B_z.std(axis=(0,1))

# For each unit, check if std is small relative to mean
print("A reset gate: units with std < 0.1:", np.sum(A_r_std < 0.1), "out of 64")
print("A update gate: units with std < 0.1:", np.sum(A_z_std < 0.1))
print("B reset gate: units with std < 0.1:", np.sum(B_r_std < 0.1))
print("B update gate: units with std < 0.1:", np.sum(B_z_std < 0.1))

print("A reset gate mean range:", A_r_mean.min(), A_r_mean.max())
print("A update gate mean range:", A_z_mean.min(), A_z_mean.max())
print("B reset gate mean range:", B_r_mean.min(), B_r_mean.max())
print("B update gate mean range:", B_z_mean.min(), B_z_mean.max())

# Look at correlation between gate mean and std
print("A_r mean vs std corr:", np.corrcoef(A_r_mean, A_r_std)[0,1])
print("A_z mean vs std corr:", np.corrcoef(A_z_mean, A_z_std)[0,1])
