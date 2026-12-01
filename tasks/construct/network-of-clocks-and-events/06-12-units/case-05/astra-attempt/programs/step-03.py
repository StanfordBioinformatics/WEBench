# WHY: Analyze saved EXECUTE outputs and independently evaluate the specified
# program. No network recurrence or hidden activations are computed here.
import json
import numpy as np

with open("/work/design.json") as f:
    design = json.load(f)
with np.load("/work/pass_1.npz") as f:
    print("EXECUTE result keys:", f.files)
    observed = f["answer__outputs"]

t = np.arange(323501, dtype=np.int64)
x1, x2, x3 = (5+t) % 7, (1+t) % 11, (3+t) % 12

def previous(signal):
    result = np.zeros_like(signal, dtype=np.int64)
    result[1:] = signal[:-1]
    return result

A = previous((x1 == 6) & (x2 == 10))
D = previous((x1 == 0) & (x2 == 0))
incoming4 = previous(A)
G4 = incoming4 * ((4 + np.cumsum(incoming4)) % 7 == 0)
B = previous(G4 * (x3 == 0))
E = previous(G4 * (x3 == 11))
incoming5 = previous(B)
G5 = incoming5 * ((2 + np.cumsum(incoming5)) % 5 == 0)
incoming6 = previous(G5)
G6 = incoming6 * ((2 + np.cumsum(incoming6)) % 5 == 0)

program_signals = np.stack([D, E, G5, G6], axis=1)
closed_form_signals = np.stack([
    (t >= first) & ((t-first) % period == 0)
    for first, period in zip(design["firsts"], design["periods"])
], axis=1)
schedule_mismatches = int(np.count_nonzero(
    program_signals != closed_form_signals))
assert schedule_mismatches == 0
print("Program versus derived schedules, steps 0..323500:",
      schedule_mismatches, "mismatches")

baseline = np.array(design["baseline"])
scales = np.array(design["scales"])
program_outputs = baseline + program_signals * scales
error = float(np.max(np.abs(observed[0] - program_outputs[:4097])))
assert error == 0
print("Pass 1, submitted h0, steps 0..4096: maximum absolute error =", error)

for sample in [1, 2]:
    print(f"Pass 1, wraparound initialization {sample}:")
    for j, name in enumerate(design["names"]):
        indices = np.flatnonzero(observed[sample, :, j] != baseline[j])
        print(f"  {name}: nonbaseline count={len(indices)}, "
              f"first indices={indices[:5].tolist()}, "
              f"observed values={np.unique(observed[sample, :, j]).tolist()}")

for j, name in enumerate(design["names"]):
    indices = np.flatnonzero(program_signals[:, j])
    print(f"Full program {name}: {len(indices)} events; "
          f"first={int(indices[0])}, last={int(indices[-1])}")

with open("/work/verification.json", "w") as f:
    json.dump({
        "execute_pass": 1,
        "submitted_h0_max_error_through_4096": error,
        "program_schedule_mismatches_through_323500": schedule_mismatches
    }, f, indent=2)
