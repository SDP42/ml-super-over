import subprocess
p = "/content/ml-super-over/src/train_pytabkit.py"
s = open(p).read()
if "NO26" not in s:
    s = s.replace("    X = prep(X)\n", "    X = prep(X)\n    if os.environ.get(\"NO26\") and val_fold is None:\n        tr = tr & (d.season.values != 2026)\n        print(\"no26 rows\", tr.sum(), flush=True)\n", 1)
    open(p, "w").write(s)
print("patched", "NO26" in open(p).read())
open("/content/driver_no26.py", "w").write(
    "import sys, numpy as np\nsys.path.insert(0, '/content/ml-super-over/src')\nimport train_pytabkit as T\n"
    "d, _, p = T.run('tabm', None)\nnp.savez('/content/out/test_tabm_no26.npz', id=d.id.values.astype(str), p=p)\nprint('saved test no26', flush=True)\n")
open("/content/switch.sh", "w").write(
    "while [ ! -f /content/out/cv_tabm_s1_f3.npz ]; do sleep 10; done\nsleep 5; pkill -f driver_s1.py; sleep 5\n"
    "cd /content && NO26=1 SEED=0 python driver_no26.py > /content/tabm_no26.log 2>&1\n")
subprocess.run("mv /content/test_gbm_no26.npz /content/mine/ 2>/dev/null; ls /content/mine | grep no26", shell=True)
subprocess.Popen("bash /content/switch.sh", shell=True, start_new_session=True)
print("switch scheduled")
