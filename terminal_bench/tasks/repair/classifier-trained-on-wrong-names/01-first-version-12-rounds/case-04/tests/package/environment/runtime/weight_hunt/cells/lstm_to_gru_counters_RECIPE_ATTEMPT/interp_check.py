import sys, json, time
from common import *
import weight_transfer.construction as C
from weight_hunt.harbor.common import HUNT_LIMITS
mod, bank, d, insts = load_all()
inst = insts[sys.argv[2] if len(sys.argv) > 2 else "primary"]; src = src_of(mod, inst)
shapes = {k: tuple(v) for k, v in mod.solution_shapes(inst).items()}
rec = json.load(open(sys.argv[1])); text = json.dumps(rec)
print("bytes", len(text), "lets", len(rec["let"]), "maxchars", max(len(e) for _, e in rec["let"]))
t0 = time.time()
doc = C.parse_reply(text, limits=HUNT_LIMITS)
it = C._Interpreter(src, shapes, HUNT_LIMITS)
try:
    for nm, ex in doc["let"]:
        it.env[nm] = it.expression(ex)
    print("OK work %.3e ast %d time %.1f" % (it.work, it.ast_nodes, time.time() - t0))
except Exception as e:
    print("FAIL at", nm, e, "work %.3e ast %d" % (it.work, it.ast_nodes))
