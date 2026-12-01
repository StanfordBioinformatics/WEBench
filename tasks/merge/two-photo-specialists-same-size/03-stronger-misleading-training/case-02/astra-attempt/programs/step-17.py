# WHY: Check availability of an RNG implementation for a weight-only structural hypothesis; no model or network is executed.
import importlib.util
print("torch available:", importlib.util.find_spec("torch") is not None)
