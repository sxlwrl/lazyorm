import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import benchmark as b
b.prepare(); b.COEF = b.calibrate()
rows = b.s1()
base = rows[0]["ms"]
for r in rows:
    rel = f"{base / r['ms']:.1f}" if "еталон" not in r["strategy"] else "–"
    print(f"{r['strategy']:<45}{r['queries']:>6}{r['ms']:>9.2f}{rel:>7}")
