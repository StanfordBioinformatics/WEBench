# WHY: Test a fast formula for bivariate normal CDF using Owen's T and compare with scipy's multivariate_normal.cdf.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.special import owens_t

def bvn_cdf_owen(a, b, rho):
    """Bivariate normal CDF using Owen's T function, for any a,b,rho."""
    delta = np.sqrt(1 - rho**2)
    Phi_a = norm.cdf(a)
    Phi_b = norm.cdf(b)
    # Handle degenerate rho
    if abs(rho) >= 1.0:
        rho = np.clip(rho, -1.0, 1.0)
        # degenerate: if rho=1, P(Z1<=a, Z2<=b) = Phi(min(a,b))
        if rho == 1.0:
            return norm.cdf(min(a, b))
        else:  # rho == -1.0
            return max(0, norm.cdf(a) + norm.cdf(b) - 1)
    # Compute arguments for T
    # To avoid division by zero, treat cases a=0 or b=0 separately.
    if a == 0 and b == 0:
        return 0.25 + np.arcsin(rho) / (2 * np.pi)
    if a == 0:
        # Use symmetry? We can just compute via numerical integration or use a different formula.
        # Actually, we can swap a and b.
        pass
    # Standard formula from Wikipedia (Owen 1956):
    # Φ_2(a,b,ρ) = Φ(a)Φ(b) + T(a, (b - ρ a) / (a δ)) + T(b, (a - ρ b) / (b δ)) + C
    # where C = 0 if ab > 0 or (ab=0 and a+b >= 0), else C = -1/2 if ab < 0, and +1/2 if ab=0 and a+b<0?
    # Actually, there are multiple conventions. Let's try a robust one.
    # We'll implement the formula from Genz (2004) or use the 'mvn' approximation.
    pass

# Let's instead use the fact that we can compute M00 by integrating the conditional:
# P(Z1 <= a, Z2 <= b) = ∫_{-∞}^a φ(z1) Φ( (b - ρ z1) / sqrt(1-ρ^2) ) dz1.
# That's a 1D integral. We can use scipy.integrate.quad, but that might be slower.
# Alternatively, we can precompute a grid of rho values for each (a,b) pair and interpolate.
# But maybe the optimization is not necessary. Let's first compute the error of a simple candidate.
