import json
from pathlib import Path
import numpy as np
from scipy.stats import binom
n, K = 1024, 256
k = np.arange(1, n + 1)
EH = float(-K * np.sum(binom.pmf(k, n, 1 / K) * (k / n) * np.log2(k / n)))
out = {"n": n, "K": K, "expected_plugin_entropy_bits": EH, "miller_madow_approx": 8 - (K - 1) / (2 * n * np.log(2)),
       "expected_distinct_values": K * (1 - (1 - 1 / K) ** n)}
(Path(__file__).resolve().parents[1] / "exact_entropy.json").write_text(json.dumps(out, indent=1))
print(out)
