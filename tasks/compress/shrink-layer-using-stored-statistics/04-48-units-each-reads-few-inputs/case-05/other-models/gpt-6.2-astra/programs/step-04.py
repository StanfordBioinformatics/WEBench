# WHY: Solve the equations from normalization constants and verify residuals and feasibility.
exec(open('/work/law.py').read())
eq=LawEquations(W)
result=least_squares(eq.residual,eq.zero,jac=eq.jac,method='trf',x_scale='jac',ftol=1e-14,xtol=1e-14,gtol=1e-14,max_nfev=500)
t=result.x
print(result.message, result.nfev, result.njev)
print("RMS/max relative v2 residual",np.sqrt(np.mean(result.fun**2)),np.max(np.abs(result.fun)))
print("eigenvalues of whitened joint covariance",np.linalg.eigvalsh(eq.whitened_law(t)))
print("input law spectrum",np.linalg.eigvalsh(eq.L@eq.whitened_law(t)@eq.L.T))
print("max absolute pre-ReLU correlation",np.max(np.abs(eq.rho(t))))
print("final Jacobian singular value range",np.linalg.svd(eq.jac(t),compute_uv=False)[[0,-1]])
np.save('/work/law_parameters.npy',t)
