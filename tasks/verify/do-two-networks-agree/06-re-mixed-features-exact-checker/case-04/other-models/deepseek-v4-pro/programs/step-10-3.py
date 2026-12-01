# WHY: The previous block may have failed due to `math.gcd` typo (should be `math.gcd`? Actually it's `math.gcd`). Let's fix and run a minimal test of the scale function.
import math
print(math.gcd(12, 8))
