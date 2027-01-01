"""Bộ điều phối: chia việc cho nhiều GPU. Gọi qua project_commands.sh; mọi lựa chọn nằm ở đầu file đó.

    run.py --method {all|paper|sft|dispat|dispat_paper|arot|arot_w|otsp|analyze|report} [--smoke]

Các phương pháp có thể chạy bằng các lệnh riêng cùng lúc. Checkpoint SFT xuất phát là chung: lệnh nào tới trước thì train,
các lệnh khác chờ hoặc làm bộ khác. Phân tích chung chạy khi mọi phương pháp của một (bộ, seed) đã xong.

Mỗi việc = (seed, bộ dữ liệu, phương pháp) chạy trọn trên MỘT GPU, đúng batch và số bước của bài. Nhiều GPU thì
nhiều việc chạy cùng lúc. Không chia một lần train ra nhiều GPU, vì như vậy batch và kết quả sẽ khác bài.
Dừng giữa chừng thì chạy lại đúng lệnh cũ để tiếp tục.
"""
import fcntl
import ctypes
import hashlib
import json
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
SELFPLAY = ("dispat", "dispat_paper", "otsp", "otsp_flat")  # các phương pháp có sinh hàng giả
CLI = {"all": MAIN, "sft": ["sft_cont"], "dispat": ["dispat"], "dispat_paper": ["dispat_paper"], "arot_w": ["arot_w"], "paper": ["dispat_paper", "arot_w"], "arot": ["arot"], "otsp": ["otsp"], "analyze": [], "report": []}
PLANNED = CLI["paper"]  # dùng cấu hình từng bộ của tác giả DiSPaT (bảng PAPER), cùng SFT xuất phát, cùng lr, batch, số bước, số vòng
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


GPUS = {"sft_cont": words("GPU_SFT", "0"), "dispat": words("GPU_DISPAT", "0"), "dispat_paper": words("GPU_DISPAT", "0"), "arot_w": words("GPU_AROT", "0"), "arot": words("GPU_AROT", "0"), "otsp": words("GPU_OTSP", "0")}
JOBS, SHARE = int(env.get("JOBS_PER_GPU", "1")), env.get("SHARE_IDLE_GPU", "1") == "1"
SEEDS = [42] if SMOKE else [int(s) for s in words("SEEDS", "42 43 44")]
SEED0 = 42 if SMOKE else int((words("ALL_SEEDS") or SEEDS)[0])  # seed đầu của cả thí nghiệm: chạy thêm hai bản phụ, model gốc và vết token
DATASETS = expand(words("SMOKE_DATASETS", "ecoli 20news-3 vifd fakejob")) if SMOKE else expand(words("DATASETS", "table1"))
ABL_DATA = ["ecoli"] if SMOKE else expand(words("ABLATION_DATASETS", "vifd ecoli"))
METHODS = MAIN if SMOKE else words("METHODS", " ".join(MAIN))
if set(METHODS) - set(MAIN):
    sys.exit(f"METHODS chỉ nhận {MAIN}")
ACTIVE = [m for m in CLI[MODE] if m in METHODS or MODE != "all"]  # việc của lệnh này; METHODS là toàn bộ các phương pháp sẽ có
PUSH, KAPPA, NEAR, RHO = env.get("AROT_PUSH", "1.0"), env.get("AROT_KAPPA", "20"), env.get("AROT_K", "20"), env.get("AROT_RHO", "0.8")  # riêng arot_w
BETA, KEEP, MARGIN = env.get("AROT_BETA", "0.5"), env.get("KEEP_CKPT", "first"), env.get("OTSP_M", "0.1")
# dispat: đúng script công bố. dispat_paper: cùng code đó, nhưng cấu hình là của các lần chạy ra số trong Bảng 1, đọc từ kho HuggingFace của tác giả
# arot_w dùng lại nguyên bảng này.
# (HoangTran223/AnoLLM_SmolLM-360M-*_Ours: tên thư mục model, log train, generation_info.json).
# Chỗ KHÔNG có trong kho, phải đoán: batch của vifd và seismic (suy từ thời gian mỗi bước), số cột sinh của vifd, batch SFT của 20news.
# identity: các model này không ghi tên loss; log 20news khớp identity, không khớp kl. Fakejob, lymphography: hai dạng cho loss như nhau.
#                lr     beta    eps    loss       số bước batch vòng số cột sinh lr SFT
PAPER = {
    "ecoli":        ("5e-5", "0.1",  "0.05", "kl",       2000,  4, 4, 3, "5e-5"),
    "vifd":         ("1e-3", "0.1",  "0.02", "identity", 2000,  8, 4, 4, "5e-5"),
    "seismic":      ("5e-5", "0.2",  "0.05", "identity", 2000,  4, 4, 6, "5e-5"),
    "lymphography": ("5e-6", "0.1",  "0.1",  "identity", 4000,  2, 1, 3, "5e-5"),
    "fakejob":      ("1e-3", "0.05", "0.2",  "identity", 20000, 4, 1, 6, "5e-3"),
    **{d: ("5e-5", "0.1", "0.02", "identity", 2000, 2, 2, 4, "5e-4") for d in NEWS}}
PAPER_BS = dict(x.split("=") for x in words("DISPAT_PAPER_BS"))  # đổi batch của phần phải đoán, ví dụ "vifd=4 seismic=2"
if set(PAPER_BS) - set(PAPER):
    sys.exit(f"DISPAT_PAPER_BS: không biết bộ {set(PAPER_BS) - set(PAPER)}")
PAPER = {d: (*v[:5], int(PAPER_BS.get(d, v[5])), *v[6:]) for d, v in PAPER.items()}
DATA_AUTHOR = ROOT / "work" / "dataset_author"  # 20news của tác giả: code gốc lấy mẫu không đặt seed nên phải dùng đúng file của họ
# bước sinh hàng giả: nếu vLLM không chạy được trên GPU này thì tự chuyển sang cách sau
GEN = [("vLLM", {}), ("HuggingFace", {"GEN_BACKEND": "hf"})]
VLLM_TRIES, vllm_ok = 2 if SMOKE else 3, set()  # vLLM có thể lỗi nhất thời khi chương trình khác trên cùng GPU đang lấy hoặc trả bộ nhớ
MODEL, K, PERM = "smol-360", 2 if SMOKE or TINY else 4, 3 if SMOKE or TINY else 21


def common(data=DATA, lr="5e-5"):
    return ["--setting", "semi_supervised", "--binning", "standard", "--n_splits", "1", "--split_idx", "0",
            "--data_dir", data, "--model", MODEL, "--lr", lr]


COMMON = common()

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
    return f"{CFG[d]} K{K} STEPS{env.get('STEPS', '0')} FP32{env.get('FP32', '0')}" + (f" {PAPER[d]} beta{BETA} push{PUSH} kappa{KAPPA} k{NEAR} rho{RHO}" if m in ("arot_w", "probe_paper") else f" beta{BETA}" if m.startswith("arot") else f" M{MARGIN}" if m == "otsp" or m == "otsp_flat" else f" {PAPER[d]}" if m in ("dispat_paper", "sft_paper") else "")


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

    def score(self, ckpt, name, perm, brief=False, data=DATA):
        f = self.sc / f"{name}.npz"
        self.step(f"score_{name}", [SRC / "score.py", "--ckpt", ckpt, "--dataset", self.ds, "--data_dir", data, "--model", MODEL, "--out", f,
                                    "--n_perm", perm, "--batch_size", self.bs * 2] + (["--brief"] if brief else []), [f])

    @property
    def base(self):
        return self.run / "sft/models/anollm_lr5e-05_standard_smolLM360_test"

    def plan(self, m):
        """Cấu hình self-play của một phương pháp trên bộ này."""
        v = PAPER[self.ds] if m in PLANNED else ("5e-5", "0.1", "0.02", "kl", self.steps, self.bs, K, 4, "5e-5")
        p = dict(zip(("lr", "beta", "eps", "f", "steps", "bs", "rounds", "ncol", "sft_lr"), v))
        if m in PLANNED and (SMOKE or TINY or int(env.get("STEPS", "0"))):
            p.update(steps=self.steps if SMOKE or int(env.get("STEPS", "0")) else p["steps"], bs=1 if TINY else p["bs"], rounds=min(p["rounds"], K))
        p["data"] = DATA_AUTHOR if m in PLANNED and self.ds in NEWS else DATA
        p["own_sft"] = p["sft_lr"] != "5e-5" or p["data"] != DATA  # SFT xuất phát khác bản dùng chung
        return p

    def iter_dir(self, m, k):
        p = self.plan(m)
        return self.run / m / "models/anollm_lr{:.0e}_standard_smolLM360_iter{}_steps{}_eps{}_beta{}_f{}_spin".format(
            float(p["lr"]), k, p["steps"], float(p["eps"]), float(p["beta"]), p["f"])

    def start(self, m):
        """Checkpoint SFT xuất phát."""
        p = self.plan(m)
        return self.run / "sft_paper/models/anollm_lr{:.0e}_standard_smolLM360_test".format(float(p["sft_lr"])) if p["own_sft"] else self.base

    def do_sft_paper(self):
        """SFT riêng khi lr hoặc dữ liệu của tác giả khác bản dùng chung. dispat_paper và arot_w cùng xuất phát từ đây."""
        p, out = self.plan(PLANNED[0]), self.start(PLANNED[0])
        self.step("sft_paper", [SRC / "official.py", "sft", "--dataset", self.ds, *common(p["data"], p["sft_lr"]), "--exp_dir", self.run / "sft_paper",
                                "--max_steps", self.steps, "--batch_size", self.bs], [out, Path(str(out) + "_data")])
        self.score(out, "sft_paper", PERM, data=p["data"])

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
        p, gen, ot = self.plan(m), self.run / m / "data", m.startswith("otsp")
        prev, com = self.start(m), common(p["data"], p["lr"])
        for k in range(p["rounds"]):
            pkl, it = gen / f"iter{k}/spin_dataset_iter{k}.pkl", self.seed * 1000 + k
            self.gen(f"{m}_gen{k}", [SRC / "official.py", "gen", "--dataset", self.ds, *com, "--base_model_dir", prev, "--output_dir", gen,
                                         "--iteration", k, "--n_target_features", p["ncol"], "--use_normal_generation", "--generation_temperature", "1.0",
                                         "--gpu_memory_utilization", env.get("VLLM_MEM", "0.25")], [pkl], it)
            w = self.run / m / f"ot_weights{k}.npy"
            if ot:
                self.step(f"{m}_ot{k}", [SRC / "otsp_weights.py", "--opponent", prev, "--gen_dir", gen, "--iteration", k, "--out", w,
                                         "--diag", self.diag / f"{m}_ot{k}.json"] + (["--flat"] if m == "otsp_flat" else []), [w])
            self.step(f"{m}_r{k}", [SRC / "official.py", "otsp" if ot else "dispat", "--dataset", self.ds, *com, "--reference_model_dir", prev,
                                       "--spin_data_dir", gen, "--exp_dir", self.run / m, "--beta", p["beta"], "--epsilon", p["eps"],
                                       "--f_divergence_type", p["f"], "--max_steps", p["steps"], "--batch_size", p["bs"], "--iteration", k],
                      [self.iter_dir(m, k)], seed=it, extra=dict(OTSP_W=str(w), OTSP_M=MARGIN) if ot else None)
            prev, last = self.iter_dir(m, k), k == p["rounds"] - 1
            self.score(prev, f"{m}_r{k}", PERM if last or m == "dispat_paper" else min(5, PERM), not last, data=p["data"])

    def keep_old_try(self, m):
        """Đổi siêu tham số của AROT thì cất kết quả lần trước vào output/tried/<bộ>/seed<s>/<tham số>/ rồi train lại. SFT và DiSPaT giữ nguyên."""
        f = self.run / m / "args.json"
        if not f.exists():
            return
        old = json.loads(f.read_text())
        name = "_".join(f"{q}{old.get(q)}" for q in ("push", "kappa", "k", "rho", "beta"))
        if name == "_".join(f"{q}{t(v)}" for q, v, t in (("push", PUSH, float), ("kappa", KAPPA, float), ("k", NEAR, int), ("rho", RHO, float), ("beta", BETA, float))):
            return
        to, probe = OUT / "tried" / self.ds / f"seed{self.seed}" / name, OUT / "probe_paper" / self.ds / f"seed{self.seed}"
        shutil.rmtree(to, ignore_errors=True)
        to.mkdir(parents=True)
        for x in [*self.sc.glob(f"{m}_r*.npz"), *self.diag.glob(f"{m}_r*.jsonl")]:
            x.replace(to / x.name)
        for x in (self.run / m, probe):
            shutil.rmtree(x, ignore_errors=True)
        for x in (m, "probe_paper"):
            (self.state / f"{x}.done").unlink(missing_ok=True)
        say(f"{self.ds}: đổi siêu tham số AROT, kết quả cũ cất ở {to.relative_to(ROOT)}")

    def do_weighted(self, m):
        """AROT có trọng số: mọi siêu tham số train lấy đúng của DiSPaT trên bộ này, chỉ loss khác."""
        p = self.plan(m)
        self.keep_old_try(m)
        self.step(m, [SRC / "train_rounds.py", "--method", m, "--init", self.start(m), "--dataset", self.ds, "--data_dir", p["data"], "--out", self.run / m,
                      "--score_dir", self.sc, "--diag_dir", self.diag, "--model", MODEL, "--rounds", p["rounds"], "--steps", p["steps"], "--batch_size", p["bs"],
                      "--lr", p["lr"], "--beta", BETA, "--push", PUSH, "--kappa", KAPPA, "--k", NEAR, "--rho", RHO, "--fp32", env.get("FP32", "0"), "--seed", self.seed, "--n_perm", PERM, "--mid_perm", PERM],
                  [self.sc / f"{m}_r{p['rounds']-1}.npz", self.run / m / f"round{p['rounds']-1}"], wipe=False)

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
        fakes = next((self.run / m / "data" for m in SELFPLAY if m not in PLANNED and (self.run / m / "data").exists()), "")
        self.step("probe", [SRC / "probe.py", "--dataset", self.ds, "--data_dir", DATA, "--base", self.base, "--out", self.probe, "--model", MODEL,
                            "--batch_size", self.bs * 2, "--trace", int(self.seed == SEED0), "--fakes", fakes,
                            "--ckpt", *ck], [self.probe / "DONE"])


    def do_probe_paper(self):
        """So DiSPaT với AROT có trọng số trên cùng hàng giả, cùng hàng test, cùng SFT xuất phát."""
        ck = [f"{m}={self.iter_dir(m, r) if m in SELFPLAY else self.run / m / f'round{r}'}" for m in PLANNED for r in [self.plan(m)["rounds"] - 1]]
        p, out = self.plan(PLANNED[0]), OUT / "probe_paper" / self.ds / f"seed{self.seed}"
        self.step("probe_paper", [SRC / "probe.py", "--dataset", self.ds, "--data_dir", p["data"], "--base", self.start(PLANNED[0]), "--out", out, "--model", MODEL,
                                  "--batch_size", self.bs * 2, "--trace", int(self.seed == SEED0), "--fakes", self.run / PLANNED[0] / "data", "--ckpt", *ck], [out / "DONE"])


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
            if set(ACTIVE) & set(PLANNED):  # chỉ các phương pháp theo cấu hình tác giả; phần phân tích riêng: probe_paper
                own = Job(d, s, "").plan(PLANNED[0])["own_sft"]
                base = t + ("sft_paper" if own else "sft")
                add(base, None, [], (d, s), lambda j, own=own: j.do_sft_paper() if own else j.do_base())
                for m in ACTIVE:
                    add(t + m, m, [base], (d, s), lambda j, m=m: j.do_selfplay(m) if m in SELFPLAY else j.do_weighted(m))
                if set(PLANNED) <= set(ACTIVE):
                    add(t + "probe_paper", None, [t + m for m in PLANNED], (d, s), lambda j: j.do_probe_paper())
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
        gone = [j.iter_dir(m, k) for k in range(j.plan(m)["rounds"] - 1)]  # vòng cuối còn dùng cho phần phân tích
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
    if set(ACTIVE) & set(PLANNED) and set(DATASETS) & set(NEWS):
        if subprocess.run([sys.executable, str(SRC / "prepare_20news_author.py"), str(ROOT / "raw/dispat_author"), str(DATA_AUTHOR)]).returncode:
            DATASETS[:] = [d for d in DATASETS if d not in NEWS]
            say("CẢNH BÁO: chưa có dữ liệu 20news của tác giả nên BỎ QUA 20news lần này. Tải xong thì chạy lại đúng lệnh cũ.")
            if not DATASETS:
                sys.exit(1)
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
            shared = t.name.endswith(("/sft", "/sft_paper", "/probe", "/probe_paper"))  # việc chung: chỉ một lệnh được làm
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
    reported, packed, t_pack = set(), 0, time.time()
    while any(x.is_alive() for x in th):
        time.sleep(5)
        if set(ACTIVE) & set(PLANNED) and not SMOKE:  # ổ đĩa server có thể bị xoá giữa chừng: gói kết quả sau mỗi việc và mỗi giờ để kéo về dần
            n = sum(t.state == "xong" and not t.name.endswith(("/sft", "/sft_paper")) for t in ts.values())
            if n > packed or time.time() - t_pack > 3600:
                report()
                packed, t_pack = n, time.time()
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
