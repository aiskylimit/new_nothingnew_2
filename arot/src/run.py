"""Bộ điều phối: chia việc cho nhiều GPU. Gọi qua project_commands.sh; mọi lựa chọn nằm ở đầu file đó.

    run.py --method {all|sft|dispat|arot|otsp|analyze|report} [--smoke]

Các phương pháp có thể chạy bằng các lệnh riêng cùng lúc. Checkpoint SFT xuất phát là chung: lệnh nào tới trước thì train,
các lệnh khác chờ hoặc làm bộ khác. Phân tích chung chạy khi mọi phương pháp của một (bộ, seed) đã xong.

Mỗi việc = (seed, bộ dữ liệu, phương pháp) chạy trọn trên MỘT GPU, đúng batch và số bước của bài. Nhiều GPU thì
nhiều việc chạy cùng lúc. Không chia một lần train ra nhiều GPU, vì như vậy batch và kết quả sẽ khác bài.
Dừng giữa chừng thì chạy lại đúng lệnh cũ để tiếp tục.
"""
import fcntl
import ctypes
import hashlib
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

env = os.environ
SRC, SMOKE = Path(__file__).resolve().parent, "--smoke" in sys.argv
ROOT = Path(env["AROT_BASE"]).resolve()  # nơi chứa model, checkpoint, kết quả
WORK = ROOT / "work" / ("smoke" if SMOKE else "main")
OUT = ROOT / "output" / ("smoke" if SMOKE else "analyze")
DATA = ROOT / "work" / "dataset"

NEWS = [f"20news-{i}" for i in range(6)]
SMALL = ["vifd", "ecoli", "lymphography", "seismic"] + NEWS
CFG = {d: (2000, 16) for d in SMALL}  # (số bước, batch) theo scripts/main_results/*.sh và README của DiSPaT
CFG["ecoli"], CFG["fakejob"] = (2000, 4), (20000, 4)
TINY = env.get("LAPTOP_TEST") == "1"  # chỉ để thử code trên máy nhỏ: batch 1, từng việc một; kết quả không dùng được
ROWS = {"SMOKE_LIMIT": "20" if TINY else "64"} if SMOKE or TINY else {}  # chạy thử thì chỉ lấy ít hàng
if TINY:
    CFG = {d: (n, 1) for d, (n, _) in CFG.items()}
MAIN = ["sft_cont", "dispat", "arot", "otsp"]
ABL = {"arot_flat": "arot", "arot_orig": "arot", "otsp_flat": "otsp"}  # bản phụ để tách riêng giá trị của OT -> phương pháp chính
SELFPLAY = ("dispat", "otsp", "otsp_flat")  # các phương pháp có sinh hàng giả
CLI = {"all": MAIN, "sft": ["sft_cont"], "dispat": ["dispat"], "arot": ["arot"], "otsp": ["otsp"], "analyze": [], "report": []}
MODE = sys.argv[sys.argv.index("--method") + 1] if "--method" in sys.argv else "all"
if MODE not in CLI:
    sys.exit(f"--method chỉ nhận {list(CLI)}")
# khoá đặt ở /tmp vì một số ổ mạng (NFS, Lustre) không hỗ trợ khoá file
LOCKS = Path("/tmp") / f"arot_{os.getuid()}_{hashlib.md5(f'{ROOT}|{SMOKE}'.encode()).hexdigest()[:12]}"


def words(name, default=""):
    return env.get(name, default).replace(",", " ").split()


def expand(xs):
    r = []
    for x in xs:
        r += {"table1": SMALL + ["fakejob"], "small": SMALL}.get(x, [x])
    bad = [x for x in r if x not in CFG]
    if bad:
        sys.exit(f"Không biết bộ dữ liệu {bad}. Chọn trong: table1, small, {list(CFG)}")
    return list(dict.fromkeys(r))


GPUS = {"sft_cont": words("GPU_SFT", "0"), "dispat": words("GPU_DISPAT", "0"), "arot": words("GPU_AROT", "0"), "otsp": words("GPU_OTSP", "0")}
JOBS, SHARE = int(env.get("JOBS_PER_GPU", "1")), env.get("SHARE_IDLE_GPU", "1") == "1"
SEEDS = [42] if SMOKE else [int(s) for s in words("SEEDS", "42 43 44")]
SEED0 = 42 if SMOKE else int((words("ALL_SEEDS") or SEEDS)[0])  # seed đầu của cả thí nghiệm: chạy thêm hai bản phụ, model gốc và vết token
DATASETS = expand(words("SMOKE_DATASETS", "ecoli 20news-3 vifd fakejob")) if SMOKE else expand(words("DATASETS", "table1"))
ABL_DATA = ["ecoli"] if SMOKE else expand(words("ABLATION_DATASETS", "vifd ecoli"))
METHODS = MAIN if SMOKE else words("METHODS", " ".join(MAIN))
if set(METHODS) - set(MAIN):
    sys.exit(f"METHODS chỉ nhận {MAIN}")
ACTIVE = [m for m in CLI[MODE] if m in METHODS or MODE != "all"]  # việc của lệnh này; METHODS là toàn bộ các phương pháp sẽ có
BETA, KEEP, MARGIN = env.get("AROT_BETA", "0.5"), env.get("KEEP_CKPT", "first"), env.get("OTSP_M", "0.1")
# bước sinh hàng giả: nếu vLLM không chạy được trên GPU này thì tự chuyển sang cách sau
GEN = [("vLLM", {}), ("HuggingFace", {"GEN_BACKEND": "hf"})]
VLLM_TRIES, vllm_ok = 2 if SMOKE else 3, set()  # vLLM có thể lỗi nhất thời khi chương trình khác trên cùng GPU đang lấy hoặc trả bộ nhớ
MODEL, K, PERM = "smol-360", 2 if SMOKE or TINY else 4, 3 if SMOKE or TINY else 21
COMMON = ["--setting", "semi_supervised", "--binning", "standard", "--n_splits", "1", "--split_idx", "0",
          "--data_dir", DATA, "--model", MODEL, "--lr", "5e-5"]

procs, plock, stop = set(), threading.Lock(), threading.Event()


class StepFailed(Exception):
    pass


def say(*x):
    line = time.strftime("%m-%d %H:%M:%S ") + ("" if MODE == "all" else f"[{MODE}] ") + " ".join(map(str, x))
    with plock:
        print(line, flush=True)
        with open(OUT / "progress.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")


def try_lock(name, wait=False):
    """Khoá giữa các lệnh đang chạy cùng lúc. Tự nhả khi chương trình kết thúc. Trả về None nếu lệnh khác đang giữ."""
    LOCKS.mkdir(parents=True, exist_ok=True)
    f = open(LOCKS / name.replace("/", "_"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        return f
    except BlockingIOError:
        f.close()
    except OSError:  # máy không hỗ trợ khoá: vẫn chạy, chỉ mất phần bảo vệ giữa các lệnh
        return f


def expected(d, s):
    """Mọi việc của một (bộ, seed), kể cả việc do lệnh khác làm."""
    t = f"{d}/seed{s}/"
    return [t + "sft"] + [t + m for m in METHODS] + ([t + m for m, g in ABL.items() if g in METHODS] if d in ABL_DATA and s == SEED0 else []) + [t + "probe"]


def fin(name):
    return WORK / "state" / f"{name}.FIN"


def config(name):
    d, _, m = name.split("/")
    return f"{CFG[d]} K{K} STEPS{env.get('STEPS', '0')} FP32{env.get('FP32', '0')}" + (f" beta{BETA}" if m.startswith("arot") else f" M{MARGIN}" if m == "otsp" or m == "otsp_flat" else "")


def finished(name):
    """Đã xong hẳn với đúng cấu hình này. Các checkpoint trung gian có thể đã được xoá."""
    f = fin(name)
    return f.exists() and f.read_text() == config(name)


class Job:
    """Một nhóm bước nối tiếp trên một GPU, cho một (bộ dữ liệu, seed)."""

    def __init__(self, ds, seed, gpu):
        self.ds, self.seed, self.gpu = ds, seed, gpu
        tag = f"{ds}/seed{seed}"
        self.run, self.logs, self.sc = WORK / "runs" / tag, OUT / "logs" / tag, OUT / "scores" / tag
        self.diag, self.probe, self.state = OUT / "train" / tag, OUT / "probe" / tag, WORK / "state" / tag
        self.steps, self.bs = CFG[ds]
        if SMOKE:
            self.steps = 20
        if int(env.get("STEPS", "0")):  # chỉ để thử nhanh, không dùng cho kết quả thật
            self.steps = int(env["STEPS"])

    def step(self, name, cmd, made=(), wipe=True, gen=False, seed=None, extra=None):
        """Chạy một lệnh. Bỏ qua nếu đã xong với đúng lệnh này; dọn sản phẩm dở dang trước khi chạy lại."""
        cmd = [sys.executable] + [str(c) for c in cmd]
        mark, sig = self.state / f"{name}.done", shlex.join(cmd[1:]).replace(str(ROOT), ".").replace(str(SRC), "src")
        snap = WORK / "snap" / self.ds / f"seed{self.seed}" / f"{name}.pt"
        if mark.exists() and mark.read_text() == sig and all(Path(x).exists() for x in made):
            return False
        if stop.is_set():
            raise StepFailed("đã dừng")
        for x in map(Path, made if wipe else ()):
            if x.exists():
                assert WORK in x.parents or OUT in x.parents
                shutil.rmtree(x) if x.is_dir() else x.unlink()
        for d in (self.logs, self.state, self.diag, self.sc):
            d.mkdir(parents=True, exist_ok=True)
        e = {k: v for k, v in env.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")}
        e.update(AROT_CHILD="1", SNAP=str(snap), SNAP_SIG=hashlib.md5(sig.encode()).hexdigest(), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=self.gpu, RUN_SEED=str(self.seed if seed is None else seed),
                 DIAG=str(self.diag / f"{name}.jsonl"), WANDB_DISABLED="true", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false",
                 PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                 VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "8"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                 CUDA_CACHE_PATH=str(ROOT / ".cache/nv"), CUDA_CACHE_MAXSIZE="4294967296", **(extra or {}))
        if not gen:
            e["TQDM_DISABLE"] = "1"
        else:
            e.pop("TQDM_DISABLE", None)  # vLLM chia cho thời gian của thanh tiến trình nên không được tắt
        e.update(ROWS)
        log, t = self.logs / f"{name}.log", time.time()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n$ [GPU {self.gpu}] {shlex.join(cmd)}\n")
            f.flush()
            pr = subprocess.Popen(cmd, cwd=WORK, env=e, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            with plock:
                procs.add(pr)
            rc = pr.wait()
            with plock:
                procs.discard(pr)
        missing = [str(x) for x in made if not Path(x).exists()]
        if rc or missing:
            raise StepFailed(f"{name}: mã {rc}" + (f", thiếu {missing}" if missing else "") + f", xem {log.relative_to(ROOT)}")
        mark.write_text(sig)
        snap.unlink(missing_ok=True)
        shutil.rmtree(f"{snap}_hf", ignore_errors=True)
        with plock, open(OUT / "times.tsv", "a") as f:
            f.write(f"{self.ds}\t{self.seed}\t{name}\t{self.gpu}\t{time.time()-t:.1f}\n")
        return True

    def score(self, ckpt, name, perm, brief=False):
        f = self.sc / f"{name}.npz"
        self.step(f"score_{name}", [SRC / "score.py", "--ckpt", ckpt, "--dataset", self.ds, "--data_dir", DATA, "--model", MODEL, "--out", f,
                                    "--n_perm", perm, "--batch_size", self.bs * 2] + (["--brief"] if brief else []), [f])

    @property
    def base(self):
        return self.run / "sft/models/anollm_lr5e-05_standard_smolLM360_test"

    def iter_dir(self, m, k):
        return self.run / m / f"models/anollm_lr5e-05_standard_smolLM360_iter{k}_steps{self.steps}_eps0.02_beta0.1_fkl_spin"

    def do_base(self):
        """SFT 2000 bước (Fakejob 20000) = AnoLLM, điểm xuất phát chung."""
        self.step("sft", [SRC / "official.py", "sft", "--dataset", self.ds, *COMMON, "--exp_dir", self.run / "sft", "--max_steps", self.steps,
                          "--batch_size", self.bs], [self.base, Path(str(self.base) + "_data")])
        self.score(self.base, "sft", PERM)
        if self.seed == SEED0:
            self.score("raw", "raw", PERM)

    def gen(self, name, cmd, made, seed):
        tries = 0
        while True:
            how, extra = GEN[0] if tries < VLLM_TRIES else GEN[-1]
            try:
                if not self.step(name, cmd, made, gen=True, seed=seed, extra=extra):
                    return
                if how == "vLLM":
                    vllm_ok.add(1)
                with open(OUT / "gen_backend.tsv", "a", encoding="utf-8") as f:
                    f.write(f"{self.ds}\t{self.seed}\t{name}\t{how}\n")
                return
            except StepFailed as e:
                if how == GEN[-1][0] or stop.is_set():
                    raise
                tries += 1
                if tries < VLLM_TRIES:
                    say("vLLM lỗi lần", tries, "- thử lại sau 60 giây -", e)
                    stop.wait(60)
                    continue
                if not vllm_ok:  # chưa chạy được lần nào: đổi hẳn cho mọi việc sau
                    with plock:
                        if GEN[0][0] == how:
                            GEN.pop(0)
                say("CHUYỂN CÁCH SINH HÀNG GIẢ:", how, "không chạy được, dùng", GEN[-1][0], "-", e)

    def do_selfplay(self, m):
        """dispat: đúng script gốc. otsp: thêm bước OT đo lỗi của hàng giả, rồi train bằng loss dùng trọng số đó. otsp_flat: trọng số đều."""
        prev, gen, ot = self.base, self.run / m / "data", m != "dispat"
        for k in range(K):
            pkl, it = gen / f"iter{k}/spin_dataset_iter{k}.pkl", self.seed * 1000 + k
            self.gen(f"{m}_gen{k}", [SRC / "official.py", "gen", "--dataset", self.ds, *COMMON, "--base_model_dir", prev, "--output_dir", gen,
                                         "--iteration", k, "--n_target_features", 4, "--use_normal_generation", "--generation_temperature", "1.0",
                                         "--gpu_memory_utilization", env.get("VLLM_MEM", "0.25")], [pkl], it)
            w = self.run / m / f"ot_weights{k}.npy"
            if ot:
                self.step(f"{m}_ot{k}", [SRC / "otsp_weights.py", "--opponent", prev, "--gen_dir", gen, "--iteration", k, "--out", w,
                                         "--diag", self.diag / f"{m}_ot{k}.json"] + (["--flat"] if m == "otsp_flat" else []), [w])
            self.step(f"{m}_r{k}", [SRC / "official.py", "otsp" if ot else "dispat", "--dataset", self.ds, *COMMON, "--reference_model_dir", prev,
                                       "--spin_data_dir", gen, "--exp_dir", self.run / m, "--beta", "0.1", "--epsilon", "0.02",
                                       "--f_divergence_type", "kl", "--max_steps", self.steps, "--batch_size", self.bs, "--iteration", k],
                      [self.iter_dir(m, k)], seed=it, extra=dict(OTSP_W=str(w), OTSP_M=MARGIN) if ot else None)
            prev, last = self.iter_dir(m, k), k == K - 1
            self.score(prev, f"{m}_r{k}", PERM if last else min(5, PERM), not last)

    def do_rounds(self, m):
        self.step(m, [SRC / "train_rounds.py", "--method", m, "--init", self.base, "--dataset", self.ds, "--data_dir", DATA, "--out", self.run / m,
                      "--score_dir", self.sc, "--diag_dir", self.diag, "--model", MODEL, "--rounds", K, "--steps", self.steps, "--batch_size", self.bs,
                      "--beta", BETA, "--fp32", env.get("FP32", "0"), "--seed", self.seed, "--n_perm", PERM],
                  [self.sc / f"{m}_r{K-1}.npz", self.run / m / f"round{K-1}"], wipe=False)

    def do_probe(self):
        ck = []
        for m in [*MAIN, *ABL]:
            c = self.iter_dir(m, K - 1) if m in SELFPLAY else self.run / m / f"round{K-1}"
            if (c / ("config.json" if m in SELFPLAY else "DONE")).exists():
                ck.append(f"{m}={c}")
        fakes = next((self.run / m / "data" for m in SELFPLAY if (self.run / m / "data").exists()), "")
        self.step("probe", [SRC / "probe.py", "--dataset", self.ds, "--data_dir", DATA, "--base", self.base, "--out", self.probe, "--model", MODEL,
                            "--batch_size", self.bs * 2, "--trace", int(self.seed == SEED0), "--fakes", fakes,
                            "--ckpt", *ck], [self.probe / "DONE"])


class Task:
    def __init__(self, name, group, need, job, fn, after=()):
        self.name, self.group, self.need, self.after, self.job, self.fn = name, group, need, after, job, fn
        self.state, self.tries, self.until = "chờ", 0, 0.0


def build():
    ts = {}

    def add(name, *x, **k):
        ts[name] = Task(name, *x, **k)
    for s in SEEDS:
        for d in DATASETS:
            t = f"{d}/seed{s}/"
            if MODE == "analyze":
                if any(fin(t + m).exists() for m in METHODS):
                    add(t + "probe", None, [], (d, s), lambda j: j.do_probe())
                continue
            add(t + "sft", None, [], (d, s), lambda j: j.do_base())
            mine = [n for n in expected(d, s) if ABL.get(n.split("/")[-1], n.split("/")[-1]) in ACTIVE]
            mine = mine or [t + m for m in ACTIVE]
            for n in mine:
                m = n.split("/")[-1]
                add(n, ABL.get(m, m), [t + "sft"], (d, s), lambda j, m=m: j.do_selfplay(m) if m in SELFPLAY else j.do_rounds(m))
            add(t + "probe", None, [t + "sft"], (d, s), lambda j: j.do_probe(), after=mine)
    return ts


def ready(name, job):
    """Phần phân tích chỉ chạy khi mọi phương pháp (kể cả của lệnh khác) đã xong. Lệnh analyze thì chạy với những gì đang có."""
    return not name.endswith("/probe") or MODE in ("all", "analyze") or all(finished(n) for n in expected(*job)[:-1])


def close(t):
    """Đánh dấu xong rồi xoá checkpoint không còn cần, do chính gói này tạo, theo KEEP_CKPT."""
    probe, m = t.name.endswith("/probe"), t.name.split("/")[-1]
    if probe and not all(finished(n) for n in expected(*t.job)[:-1]):
        return
    fin(t.name).parent.mkdir(parents=True, exist_ok=True)
    fin(t.name).write_text(config(t.name))
    if KEEP == "all":
        return
    j, gone = Job(*t.job, ""), []
    if m in SELFPLAY:
        gone = [j.iter_dir(m, k) for k in range(K - 1)]  # vòng cuối còn dùng cho phần phân tích
    if probe and (KEEP == "none" or (KEEP == "first" and j.seed != SEED0)):
        gone = [j.run]
    for x in gone:
        shutil.rmtree(x, ignore_errors=True)


def main():
    for d in (WORK, OUT):
        d.mkdir(parents=True, exist_ok=True)
    link = WORK / "HuggingFaceTB" / "SmolLM-360M"  # tên model trong script gốc trở thành đường dẫn thư mục, không cần mạng
    link.parent.mkdir(exist_ok=True)
    if not link.exists():
        link.unlink(missing_ok=True)
        link.symlink_to(ROOT / "models" / "SmolLM-360M")
    if MODE == "report":
        sys.exit(0 if report() else 1)
    held = [(m, try_lock("method_" + m)) for m in (ACTIVE or ["analyze"])]
    if any(f is None for _, f in held):
        print(f"Đang có lệnh khác chạy {[m for m, f in held if f is None]} trong thư mục này", flush=True)
        sys.exit(3)
    ts, cv = build(), threading.Condition()
    for n, t in ts.items():  # việc đã xong hẳn và đã dọn checkpoint thì không chạy lại
        if finished(n):
            t.state = "xong"
    pool = {m: GPUS[m] for m in ACTIVE} or {"analyze": GPUS["arot"]}
    say(f"{len(ts)} việc; GPU: {pool}; {JOBS} việc/GPU; cho mượn GPU rảnh: {SHARE}; seed {SEEDS}; bộ {DATASETS}")

    def usable(t, group):
        return t.group in (None, group) or SHARE

    def pick(group):
        """Trả về (việc, còn phải chờ không). Ưu tiên việc của nhóm mình, rồi việc chung, rồi giúp nhóm khác."""
        best, wait = None, False
        for t in ts.values():
            if t.state != "chờ" or not usable(t, group):
                continue
            if t.until > time.time():
                wait = True
                continue
            st = [ts[n].state for n in t.need]
            if "lỗi" in st:
                t.state = "lỗi"
                say("BỎ QUA", t.name, "vì SFT xuất phát bị lỗi")
                cv.notify_all()
                continue
            if any(x != "xong" for x in st) or any(ts[n].state in ("chờ", "chạy") for n in t.after):
                wait = True
                continue
            if not ready(t.name, t.job):  # phương pháp khác chưa xong: chờ nếu lệnh này còn việc, không thì để lệnh xong sau cùng làm
                if any(q.state in ("chờ", "chạy") and not q.name.endswith("/probe") for q in ts.values()):
                    wait = True
                else:
                    t.state = "để sau"
                continue
            rank = 0 if t.group == group else 1 if t.group is None else 2
            if best is None or rank < best[0]:
                best = (rank, t)
        return (best[1] if best else None), wait

    def worker(group, gpu):
        while not stop.is_set():
            with cv:
                t, wait = pick(group)
                if t is None:
                    if not wait and not any(q.state == "chạy" for q in ts.values()):
                        return
                    cv.wait(20)
                    continue
                t.state = "chạy"
                t.tries += 1
            shared = t.name.endswith(("/sft", "/probe"))  # việc chung: chỉ một lệnh được làm
            guard = try_lock(t.name) if shared else None
            if shared and (guard is None or finished(t.name)):
                with cv:
                    t.state, t.tries, t.until = ("chờ", t.tries - 1, time.time() + 10) if guard is None else ("xong", t.tries, 0)
                    cv.notify_all()
                continue
            t0 = time.time()
            say(f"GPU {gpu}: bắt đầu {t.name}" + (f" (lần {t.tries})" if t.tries > 1 else ""))
            try:
                t.fn(Job(*t.job, gpu))
                close(t)
                res = "xong"
            except StepFailed as e:
                res = "chờ" if t.tries < 2 and not stop.is_set() else "lỗi"
                say("LỖI", t.name, "-", e, "- sẽ thử lại" if res == "chờ" else "")
                stop.wait(20)
            except Exception as e:  # noqa: BLE001
                res = "lỗi"
                say("LỖI", t.name, "-", type(e).__name__, e)
            with cv:
                t.state = res
                n = sum(q.state == "xong" for q in ts.values())
                cv.notify_all()
            if guard:
                guard.close()
            if res == "xong":
                say(f"GPU {gpu}: xong {t.name} sau {(time.time()-t0)/60:.1f} phút [{n}/{len(ts)}]")

    def halt(*_):
        stop.set()
        for pr in list(procs):
            try:
                os.killpg(pr.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        print("Đã dừng. Chạy lại đúng lệnh cũ để tiếp tục.", flush=True)
        os._exit(130)
    signal.signal(signal.SIGINT, halt)
    signal.signal(signal.SIGTERM, halt)
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # script gọi file này bị giết đột ngột (job hết giờ) thì cũng dừng, không chiếm GPU của người khác
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # mất kết nối SSH mà không dùng nohup/tmux
        signal.signal(signal.SIGHUP, halt)

    slots = list(dict.fromkeys((m, g) for m, gs in pool.items() for g in gs))
    th = [threading.Thread(target=worker, args=s, daemon=True) for s in slots for _ in range(JOBS)][:1 if TINY else None]
    for x in th:
        x.start()
        time.sleep(1)
    reported = set()
    while any(x.is_alive() for x in th):
        time.sleep(5)
        for s in SEEDS[:-1]:  # xong một seed thì làm báo cáo tạm để kéo về xem trước
            if s not in reported and all(t.state in ("xong", "lỗi", "để sau") for n, t in ts.items() if f"/seed{s}/" in n):
                reported.add(s)
                report()
    report()
    bad, later = ([n for n, t in ts.items() if t.state in x] for x in (("chờ", "chạy", "lỗi"), ("để sau",)))
    if later:
        say(f"{len(later)} phần phân tích chung chưa đủ phương pháp: lệnh nào xong sau cùng sẽ tự làm, hoặc gọi: bash project_commands.sh analyze")
    say("HOÀN TẤT" if not bad else f"CÒN {len(bad)} VIỆC LỖI: {bad}")
    sys.exit(1 if bad else 0)


def report():
    e = dict(env, PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="", **ROWS)
    rc, _guard = 0, try_lock("report", wait=True)
    for s in ("report.py", "pack.py"):
        with open(OUT / f"{s[:-3]}.log", "w", encoding="utf-8") as f:
            rc |= subprocess.run([sys.executable, str(SRC / s), str(OUT)], env=e, stdout=f, stderr=subprocess.STDOUT).returncode
    say("Đã cập nhật báo cáo" if rc == 0 else f"Báo cáo có mục lỗi, xem {OUT.relative_to(ROOT)}/report.log (số liệu thô vẫn đầy đủ)")
    return rc == 0


if __name__ == "__main__":
    main()
