import sys, json, time
from common import *
from gen_recipe import build
mod, bank, d, insts = load_all()
name = sys.argv[1]; NIT = int(sys.argv[2]); B = int(sys.argv[3])
inst = insts[name]; src = src_of(mod, inst)
shapes = {k: tuple(v) for k, v in mod.solution_shapes(inst).items()}
t0 = time.time()
SUB = int(sys.argv[4]) if len(sys.argv) > 4 else 8
R, params = build(src, shapes, B=B, NIT=NIT, sub=SUB, lams=(1e-1, 1.0, 10.0))
print(R.stats(), "build", round(time.time() - t0, 1), flush=True)
print("losses:", [round(float(np.sqrt(np.min(R.val(f"loss{i}")) / R.val("YB").var())), 4) for i in range(NIT + 1)]); print("sel:", [np.round(R.val(f"sel{i}"), 2).tolist() for i in range(1, NIT + 1)])
Pp = R.params_eval(params)
ev = mod.evaluate(inst, Pp)
print(name, "nrmse", round(ev["nrmse"], 4), "late", round(ev["late_nrmse"], 4), "success", ev["success"])
rec = R.recipe(params)
json.dump(rec, open(f"recipe_B{B}_N{NIT}.json", "w"))
