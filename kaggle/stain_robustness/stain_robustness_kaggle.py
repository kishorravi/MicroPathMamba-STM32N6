# Kaggle script: test-time stain / acquisition robustness of the trained f0_s1 checkpoints on CRC-VAL-HE-7K.
# Inputs: dataset imrankhan77/crc-val-he-7k; kernel outputs micropathmamba-train-4 (checkpoints, -3 as
# fallback) and mamba-ssm-wheels. No training. Output: /kaggle/working/stain/<model>/<condition>.npz + CSVs.
import glob, os, subprocess, sys, time
REPO, BRANCH = "https://github.com/kishorravi/MicroPathMamba-STM32N6.git", "claude/project-thread-pwwdox"
W = "/kaggle/working"; CODE = f"{W}/code"; OUT = f"{W}/stain"
def sh(c, check=True):
    print("$", c, flush=True); r = subprocess.run(["bash", "-o", "pipefail", "-c", c])
    if check and r.returncode: raise RuntimeError(c)
    return r.returncode
sh(f"rm -rf {CODE} && git clone -q --depth 1 --branch {BRANCH} {REPO} {CODE}")
os.chdir(CODE); sys.path.insert(0, CODE)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)
sh("pip install -q timm einops scikit-image")
def find(pattern, depths=range(1, 7)):
    return sorted(set(sum((glob.glob("/kaggle/input/" + "*/" * k + pattern) for k in depths), [])))
wheels = find("mamba_wheels/*.whl", range(0, 6))
try:
    if not wheels: raise RuntimeError("no prebuilt mamba-ssm wheels attached")
    sh("pip install -q --no-deps " + " ".join(wheels))
    import mamba_ssm.ops.selective_scan_interface  # noqa
    print("official mamba-ssm")
except Exception as e:
    print("using pure-PyTorch shim:", repr(e)[:200])
    sh(f"pip install -q -e {CODE}/kaggle/mamba_ssm_shim || true", check=False)
    os.environ["PYTHONPATH"] = f"{CODE}/kaggle/mamba_ssm_shim:" + os.environ.get("PYTHONPATH", "")
sh("pip install -q --no-deps mambavision")
data = [d for d in find("CRC-VAL-HE-7K") if os.path.isdir(f"{d}/ADI")]
assert data, "attach imrankhan77/crc-val-he-7k"
TAGS = ["micropathmamba", "micropathmamba_kd-mambavision_t", "micropathmamba_cnn", "mambavision_t", "convnextv2_t",
        "efficientnet_lite0", "mobilenetv3_s", "mobilenetv4_s", "mobileone_s0", "repvit_m0_9", "fastvit_t8"]
args = []
for t in TAGS:
    hits = find(f"runs/{t}/f0_s1/best.pt")
    hits.sort(key=lambda p: ("train-4" not in p, "train-3" not in p, p))   # prefer the newest training kernel
    print(t, "->", hits[:1], "of", len(hits)); 
    if hits: args += ["--model", f"{t}={hits[0]}"]
t0 = time.time()
sh(f"python scripts/stain_robustness.py --data {data[0]} --out {OUT} --bs 128 --workers 4 " + " ".join(args)
   + f" 2>&1 | tee {W}/log_stain.txt", check=False)
print(f"done in {(time.time()-t0)/3600:.2f} h")
sh(f"cd {W} && zip -qr stain_results.zip stain log_stain.txt", check=False)
