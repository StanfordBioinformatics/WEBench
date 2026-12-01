# WHY: Numerically compute M10, M01, M11 via one-dimensional quadrature to verify closed forms.
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad

def numerical_M10(h, k, rho):
    s = np.sqrt(1 - rho**2)
    def integrand(u):
        return u * norm.pdf(u) * norm.cdf((rho*u - k)/s)
    res, err = quad(integrand, h, np.inf)
    return res

def numerical_M01(h, k, rho):
    # symmetric
    return numerical_M10(k, h, rho)

def numerical_M11(h, k, rho):
    s = np.sqrt(1 - rho**2)
    def integrand(u):
        # E[V I_{V>k}|U=u]
        cond_mean = rho * u
        # E[V I_{V>k}] = cond_mean * Phi((cond_mean - k)/s) + s * phi((k - cond_mean)/s)
        # careful: E[V I_{V>k}] = cond_mean * P(V>k) + s * phi((k - cond_mean)/s) because for X~N(mu, sigma^2), E[X I_{X>k}] = mu * Phi((mu - k)/sigma) + sigma * phi((k - mu)/sigma)
        alpha = (cond_mean - k) / s
        E_V = cond_mean * norm.cdf(alpha) + s * norm.pdf(alpha)
        return u * norm.pdf(u) * E_V
    res, err = quad(integrand, h, np.inf)
    return res

# Test cases
test_cases = [
    (0.3, -0.2, 0.5),
    (-0.3, -0.2, 0.5),
    (0.3, -0.2, -0.5),
    (0.3, -0.2, 0.9),
]
for a, b, rho in test_cases:
    h = -a
    k = -b
    M10_num = numerical_M10(h, k, rho)
    M01_num = numerical_M01(h, k, rho)
    M11_num = numerical_M11(h, k, rho)
    L_num = norm.cdf(-h) - numerical_M10(h, k, 0.0)? Wait, L is just P(U>h, V>k). We can compute L using bivariate normal CDF.
    from scipy.stats import multivariate_normal
    cov = np.array([[1.0, rho], [rho, 1.0]])
    mn = multivariate_normal(mean=[0.0, 0.0], cov=cov)
    L_num = mn.cdf([-h, -k])  # P(U <= -h, V <= -k) = P(U>h, V>k)?? Actually P(U > h, V > k) = P(-U < -h, -V < -k) = Phi2(-h, -k; rho). Yes.
    # Check M10 formula
    s = np.sqrt(1 - rho**2)
    phi_h = norm.pdf(h)
    phi_k = norm.pdf(k)
    M10_form = phi_h * norm.cdf((rho*h - k)/s) + rho * phi_k * norm.cdf((rho*k - h)/s)
    M01_form = phi_k * norm.cdf((rho*k - h)/s) + rho * phi_h * norm.cdf((rho*h - k)/s)
    # M11 formula from Rosenbaum
    phi2_hk = 1.0/(2*np.pi*s) * np.exp(- (h**2 - 2*rho*h*k + k**2)/(2*s**2))
    term1 = rho * L_num
    term2 = (1 - rho**2) * phi2_hk
    term3 = rho * ( h * phi_h * norm.cdf((k - rho*h)/s) + k * phi_k * norm.cdf((h - rho*k)/s) )
    M11_form = term1 + term2 + term3
    # Overall expectation
    I_num = M11_num + a*M01_num + b*M10_num + a*b*L_num
    I_form = M11_form + a*M01_form + b*M10_form + a*b*L_num  # use L_num same
    print(f"a={a:.3f}, b={b:.3f}, rho={rho:.3f}")
    print(f"  M10: num={M10_num:.6f}, form={M10_form:.6f}, diff={M10_num - M10_form:.6e}")
    print(f"  M01: num={M01_num:.6f}, form={M01_form:.6f}, diff={M01_num - M01_form:.6e}")
    print(f"  M11: num={M11_num:.6f}, form={M11_form:.6f}, diff={M11_num - M11_form:.6e}")
    print(f"  L: {L_num:.6f}")
    print(f"  I: num={I_num:.6f}, form={I_form:.6f}, diff={I_num - I_form:.6e}")
