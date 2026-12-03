import sys, unittest, os, collections, dis, types
sys.path.insert(0, os.getcwd())
root = os.path.realpath("lazyorm")
hit = collections.defaultdict(set)
def tracer(frame, event, arg):
    f = frame.f_code.co_filename
    if not f.startswith(root): return None
    def local(fr, ev, a):
        if ev == "line": hit[f].add(fr.f_lineno)
        return local
    hit[f].add(frame.f_lineno)
    return local
def lines_of(path):
    src = open(path, encoding="utf-8").read()
    code = compile(src, path, "exec"); out=set(); st=[code]
    while st:
        c = st.pop()
        for _, _, ln in c.co_lines():
            if ln: out.add(ln)
        st += [k for k in c.co_consts if isinstance(k, types.CodeType)]
    # сигнатури не рахуються окремо
    return out
names = sys.argv[1:] or ["tests.test_lazyorm", "tests.test_extended", "tests.test_sqlalchemy_adapter"]
for m in [k for k in sys.modules if k.startswith("lazyorm")]: del sys.modules[m]
sys.settrace(tracer)
s = unittest.defaultTestLoader.loadTestsFromNames(names)
r = unittest.TextTestRunner(stream=open(os.devnull,"w")).run(s)
sys.settrace(None)
print("tests:", r.testsRun, "fail:", len(r.failures), "err:", len(r.errors), "skip:", len(r.skipped))
T=M=0
for dp, dn, fn in os.walk(root):
    for n in sorted(fn):
        if not n.endswith(".py"): continue
        f = os.path.join(dp, n); ex = lines_of(f)
        if not ex: continue
        cov = ex & hit[f]; T+=len(ex); M+=len(cov)
        print(f"{os.path.relpath(f, root):26s} {len(ex):4d} {len(cov):4d} {len(cov)/len(ex)*100:5.1f}%", sorted(ex-cov) if os.environ.get("MISS") else "")
print("TOTAL", T, M, f"{M/T*100:.1f}%")
