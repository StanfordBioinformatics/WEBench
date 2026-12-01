"""Tiny builder for weight-transfer-v1 recipes with eager numpy evaluation (for development)."""
import json, time
import numpy as np

class _NP:
    """Restricted numpy proxy exposing only the recipe-language functions."""
    pi = np.pi; e = np.e; newaxis = None
    class linalg:
        @staticmethod
        def svd(a, full_matrices=False, compute_uv=True):
            assert not full_matrices and a.ndim == 2 and max(a.shape) <= 1024, a.shape
            return np.linalg.svd(a, full_matrices=False, compute_uv=compute_uv)
for _n in ["array", "zeros", "ones", "full", "eye", "arange", "shape", "reshape", "transpose", "concatenate",
           "stack", "pad", "repeat", "tile", "diag", "sum", "mean", "std", "max", "min", "clip", "minimum",
           "maximum", "where", "abs", "tanh", "sin", "cos", "sqrt", "exp", "log", "matmul"]:
    setattr(_NP, _n, staticmethod(getattr(np, _n)))

class Builder:
    def __init__(self, source, shapes, eager=True):
        self.lets = []
        self.env = {"np": _NP, "source": source, "shapes": shapes}
        self.i = 0
        self.eager = eager
        self.t_eval = 0.0
        self.names = set()

    def let(self, expr, name=None):
        if name is None:
            name = f"v{self.i}"; self.i += 1
        assert name not in self.names, name
        self.names.add(name)
        self.lets.append([name, expr])
        if self.eager:
            t0 = time.time()
            with np.errstate(all="ignore"):
                val = eval(expr, {"__builtins__": {}}, self.env)
            self.t_eval += time.time() - t0
            self.env[name] = val
        return name

    def val(self, name):
        return self.env[name]

    def recipe(self, params):
        return {"format": "weight-transfer-v1", "let": self.lets, "params": params}

    def params_eval(self, params):
        return {k: np.asarray(eval(v, {"__builtins__": {}}, self.env), dtype=np.float64) for k, v in params.items()}

    def stats(self):
        n = len(self.lets)
        chars = max(len(e) for _, e in self.lets) if self.lets else 0
        return f"lets={n} maxchars={chars} t_eval={self.t_eval:.1f}s"

def run_interpreter(recipe, source, shapes):
    import sys
    sys.path.insert(0, "/workspace/WEBench/wsp_bench")
    from weight_hunt.harbor.common import construct
    return construct(recipe, source, shapes)
