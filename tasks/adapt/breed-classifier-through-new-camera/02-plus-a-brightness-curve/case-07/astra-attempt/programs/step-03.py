# WHY: Calculate closed-form camera approximation statistics to assess affine inversion error.
import numpy as np
s = np.load("/work/source_arrays.npz")
a = np.load("/work/camera_analysis.npz")
A, gam, r = a["A"], a["gamma"], a["r"]
d, e = a["minimax_d"], a["minimax_e"]

# Integrals over scalar standardized pre-response intensity t uniform on [-2r,2r].
# The camera response is z(t)=2*((1+t/2)**gamma-1).
def moment_power(k):
    return ((1+r)**(k+1)-(1-r)**(k+1))/(2*r*(k+1))
m1 = moment_power(gam)
m2 = moment_power(2*gam)
mean_z = 2*(m1-1)
mean_zero_e = -d*mean_z
var_z = 4*(m2-m1*m1)
mean_tz = 4*(moment_power(gam+1)-moment_power(gam))
var_t = 4*r*r/3
print("Secant inverse slopes:", d)
print("Worst-case-centred offsets:", e)
print("Zero-mean-error offsets:", mean_zero_e)
print("Worst-case-centred mean RGB error:", np.linalg.solve(A, d*mean_z+e))
print("Zero-mean-error folded RGB offset:", np.linalg.solve(A,mean_zero_e))
for label,offset in [("worst_case",e),("zero_mean",mean_zero_e)]:
    rms2=d*d*var_z+var_t-2*d*mean_tz+(d*mean_z+offset)**2
    print(label, "scalar RMS errors", np.sqrt(np.maximum(rms2,0)))
    print(label, "scalar maximum absolute errors",
          a["minimax_err"]+np.abs(offset-e))
np.savez("/work/camera_centres.npz", mean_zero_e=mean_zero_e, mean_z=mean_z,
         var_z=var_z, mean_tz=mean_tz, var_t=var_t)
