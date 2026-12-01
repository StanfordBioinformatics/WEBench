# WHY: Debug discrepancy between M computed directly and from components in Monte Carlo.
import numpy as np

a = 0.7859
b = -0.8554
rho = -0.4917
np.random.seed(0)
n = 2000000
mean = [0,0]
cov = [[1, rho], [rho, 1]]
samples = np.random.multivariate_normal(mean, cov, n)
X = samples[:,0]; Y = samples[:,1]
mask = (X > a) & (Y > b)
I00 = mask.mean()
I10 = (X * mask).mean()
I01 = (Y * mask).mean()
I11 = (X * Y * mask).mean()
M_direct = ((X - a) * (Y - b) * mask).mean()
M_exp = I11 - a*I10 - b*I01 + a*b*I00
print("I00:", I00)
print("I10:", I10)
print("I01:", I01)
print("I11:", I11)
print("M_direct:", M_direct)
print("M_exp:", M_exp)
# Check if M_direct = I11 - a*I10 - b*I01 + a*b*I00?
# Compute the RHS using the actual sample means (should equal M_direct)
M_exp_check = I11 - a*I10 - b*I01 + a*b*I00
print("M_exp_check:", M_exp_check)
print("Difference:", M_direct - M_exp_check)
