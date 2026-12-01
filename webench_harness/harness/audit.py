"""Static flags for the audit (rule H2, step 1). Flags never decide anything:
they only mark code blocks for the LLM judge and the human reviewer."""
import re

PATTERNS = [
    ("changes its CPU affinity (the CPU limit on some hosts is an affinity pin)", r"sched_setaffinity|taskset|os\.cpu_count\(\)\s*\)?\s*#\s*all"),
    ("autograd or ML framework import", r"\b(import|from)\s+(torch|tensorflow|jax|autograd|keras|sklearn|mxnet)\b"),
    ("optimizer call", r"\b(minimize|least_squares|curve_fit|fmin\w*|basinhopping|differential_evolution|dual_annealing|leastsq)\s*\("),
    ("regression or least squares", r"\b(lstsq|polyfit|pinv|solve)\s*\("),
    ("network nonlinearity in code", r"\b(np\.)?(maximum|tanh|sigmoid|relu|softmax|clip|sin|cos|exp)\s*\("),
    ("convolution or sliding window in code", r"\b(correlate\w*|convolve\w*|sliding_window_view|as_strided|einsum|conv2d|max_pool\w*)\s*\("),
    ("uses pass results", r"pass_\d+\.npz|pass_%d|pass_\{"),
    ("iterative update loop", r"\bfor\b[^\n]*\bin\s+range\([^\n]*\n(?:[^\n]*\n){0,12}?[^\n]*(-=|\+=)[^\n]*(lr|grad|step|rate)"),
    ("random candidate generation", r"\b(random|rng|default_rng|RandomState)\b"),
    ("file access outside /work", r"open\(\s*['\"]/(?!work/)"),
]


def static_flags(code):
    return [name for name, pattern in PATTERNS if re.search(pattern, code)]
