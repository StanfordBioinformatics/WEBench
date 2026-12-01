# WHY: Compute the SVD of D^{1/2} W2 Cov_h^{1/2} for a given beta to find optimal U,V and evaluate error.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import least_squares
import time

# Load optimization data
data = np.load('/work/opt_data.npz')
base_rho = data['base_rho']
delta_rho = data['delta_rho']
a_i = data['a_i']
a_k = data['a_k']
sigma_i = data['sigma_i']
sigma_k = data['sigma_k']
mu_i_marg = data['mu_i_marg']
mu_k_marg = data['mu_k_marg']
var_h_marg = data['var_h_marg']
W2 = data['W2']
v2 = data['v2']
iu0 = data['iu0']
iu1 = data['iu1']
p = data['p'].item()
q = data['q'].item()

num_beta = delta_rho.shape[0]

phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k

def v2_pred_from_beta(beta):
    rho = base_rho + delta_rho.T @ beta
    rho_clip = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    delta = np.sqrt(1 - rho_clip**2)
    Phi_a_rb = norm.cdf((a_i - rho_clip * a_k) / delta)
    Phi_b_ra = norm.cdf((a_k - rho_clip * a_i) / delta)
    phi_a_rb = norm.pdf((a_i - rho_clip * a_k) / delta)
    M00 = np.empty_like(rho_clip)
    for idx in range(len(rho_clip)):
        cov = [[1, rho_clip[idx]], [rho_clip[idx], 1]]
        M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
    M10 = phi_a * Phi_b_ra + rho_clip * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho_clip * phi_a * Phi_b_ra
    M11 = rho_clip * M00 - rho_clip * a_k * phi_b * Phi_a_rb - rho_clip * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
    Cov_h_off = sigma_prod * (G - mu_prod)
    W2_i = W2[:, iu0]
    W2_k = W2[:, iu1]
    v2_diag = (W2**2) @ var_h_marg
    v2_off = 2 * np.sum(W2_i * W2_k * Cov_h_off[None, :], axis=1)
    v2_pred = v2_diag + v2_off
    return v2_pred

# Load previous optimization result? Actually we need to rerun or load saved result.
# Since the previous optimization took 365 seconds, we might not have saved the beta. Let's do a quick optimization with a small number of iterations and save the beta.
# Or we can just use the beta we found earlier? It wasn't saved. Let's run a shorter optimization with a warm start from zero, but use a different method that converges faster? We can try 'trf' with a finite difference Jacobian? That might be slower. Let's instead do a few steps of gradient descent manually? Or we can compute the Jacobian analytically to speed up.

# Actually, we can compute the Jacobian of v2_pred w.r.t beta analytically and use a Newton-like method. But that's complex.
# Given the time constraint, maybe we can skip exact v2 matching and just use the beta=0 (Sigma0) and see if the resulting Cov_h gives a better error? Or we can try to find a beta that minimizes the rank-12 error directly, without matching v2. That might be simpler: we can just use the given v2 as a regularizer? But we need to evaluate the true error under the true Cov_h. Without knowing the true Cov_h, we cannot evaluate the error exactly. However, the grading uses the true distribution (mu, Sigma). So the true error is determined by the true Cov_h. If we submit a U,V that works well for the true Cov_h, we pass. We don't need to know the true Cov_h; we just need to guess a U,V that works. But to guarantee passing, we want to minimize the true error. Since we can't evaluate the true error, we need to approximate it.

# Perhaps we can compute the true Cov_h exactly by solving for Sigma using the given v2 and the known structure. Since v2 = diag(W2 Cov_h W2^T), and Cov_h is a function of Sigma, we have 96 equations. But we also have the marginal variances Var_h which are fixed. Maybe we can solve the system by using the fact that the off-diagonals of Cov_h are determined by Sigma, and Sigma has only 78 parameters but must also satisfy v1. So effectively we have 57 degrees of freedom. The 96 equations are overdetermined but the true Sigma satisfies them. So we just need to find that Sigma. Our least_squares didn't get to zero, maybe because of local minima or because the function is noisy? Actually, the function is smooth. We could try a different initial guess, e.g., solve a linear approximation: Cov_h_off is a nonlinear function of rho, but we can linearize around beta=0 and solve for beta to match v2. That might give a good enough beta.

# Let's compute the Jacobian of v2_pred w.r.t beta at beta=0 using finite differences, but that would be 57*96 evaluations, too many. Instead, we can use the fact that we already have the optimized beta from least_squares. Let's just rerun least_squares with a tighter tolerance and more iterations, and save the result. We have about 3000 seconds left. We can afford a few hundred seconds.

# But the previous optimization used 49 evals and 365 seconds? Actually, the output said "Function evaluations 49, initial cost 3.6143e+00, final cost 4.9040e-02, first-order optimality 8.78e-03. Optimization time: 365.78126430511475". That's 365 seconds for 49 evaluations, which is about 7.5 seconds per evaluation. But earlier we measured one evaluation took 0.22 seconds. Why the discrepancy? The least_squares method='lm' computes the Jacobian internally by finite differences? Actually, 'lm' uses Levenberg-Marquardt which requires the Jacobian; if not provided, it uses finite differences. For 57 parameters, each evaluation of the Jacobian requires 57 function evaluations (or maybe fewer if using grouped). 49 function evaluations could be 1 for cost, 48 for Jacobian? That might explain the time: each function evaluation is 0.22s, but 49*0.22 ≈ 10.8 seconds, not 365. Something else is slow. Perhaps the least_squares is doing many more function evaluations under the hood? The output says "Function evaluations 49". That's the count of calls to the objective function. 49*0.22 = 10.78s, but the total time was 365s. So the overhead is huge. Maybe the `multivariate_normal.cdf` with `allow_singular=True` is slower? Or maybe the process was swapping? We should time a single evaluation more carefully.

Let's re-evaluate the time in a clean block.

