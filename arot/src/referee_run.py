"""Xếp việc cho referee.py: mỗi GPU chạy SLOTS việc cùng lúc, GPU nào rảnh lấy việc kế tiếp. Bộ chữ chưa có SFT thì train SFT trước.
python referee_run.py <AROT_BASE>. Chạy lại: việc xong rồi được bỏ qua."""
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

B, SRC, env = Path(sys.argv[1]).resolve(), Path(__file__).resolve().parent, os.environ
W, O, LOG, ZIP, DATA = B / "work/main", B / "output/referee", B / "output/arot.log", B / "output/download.zip", B / "work/dataset"
GPUS, SLOTS, ONLY = env.get("GPUS", "0 1").split(), int(env.get("SLOTS", "6")), env.get("DATASETS", "").split()
EXTRA = env.get("REFEREE_ARGS", "").split()
NEWS = [f"20news-{i}" for i in range(6)]
SFT = {"fakejob": ("5e-3", 20000, 4), **{d: ("5e-4", 2000, 16) for d in NEWS}}  # lr, số bước, batch của SFT xuất phát: như bản của Hoàng (run.py, bảng PAPER và CFG)
MID = {"vifd": 7, "seismic": 11, "fakejob": 3}  # số thứ tự cột ở các vòng giữa; SFT và vòng cuối luôn chấm đủ 21 như bài
# CHUẨN: cấu hình gốc trên đủ 11 bộ, để so với Bảng 1 của Hoàng. DÒ THỬ: 9 lần, mỗi lần chỉ khác cấu hình gốc ĐÚNG MỘT thứ, để biết phương pháp nhạy với tham số nào.
BASE, NO_PUSH, FASTER = ("5e-5", "1"), ("5e-5", "0"), ("3e-4", "1")
GRID = {"vifd": [BASE, NO_PUSH, FASTER], "seismic": [BASE, NO_PUSH, FASTER], "ecoli": [BASE, NO_PUSH, FASTER], "lymphography": [BASE],
        "fakejob": [BASE, NO_PUSH, FASTER], "20news-0": [BASE, NO_PUSH], **{d: [BASE] for d in NEWS[1:]}}
MAX_JOBS = 20  # không tính SFT


def sft_dir(d):
    if d in SFT:
        return W / f"runs/{d}/seed42/sft_ref/models/anollm_lr{float(SFT[d][0]):.0e}_standard_smolLM360_test"
    return W / f"runs/{d}/seed42/sft/models/anollm_lr5e-05_standard_smolLM360_test"


def sft_ready(d):
    return (sft_dir(d) / "model.safetensors").exists() and (d not in SFT or (W / f"runs/{d}/seed42/sft_ref/DONE").exists())


order = [d for d in GRID if not ONLY or d in ONLY]
sft = [("sft", d) for d in order if d in SFT and not sft_ready(d)]
jobs = sft[:1] + [("run", "fakejob", *c) for c in GRID["fakejob"] if "fakejob" in order]  # Fakejob lâu nhất: SFT chạy đầu tiên, xong SFT thì được ưu tiên ngay
for i in range(3):  # mỗi bộ một cấu hình rồi mới tới cấu hình thứ hai: có kết quả sớm cho mọi bộ
    jobs += [("run", d, *GRID[d][i]) for d in order if i < len(GRID[d]) and d not in SFT] + (sft[1:] if i == 0 else []) + [("run", d, *GRID[d][i]) for d in order if i < len(GRID[d]) and d in NEWS]
assert sum(j[0] == "run" for j in jobs) <= MAX_JOBS, "quá số lần chạy cho phép"
name = lambda j: f"sft_{j[1]}" if j[0] == "sft" else f"{j[1]}_lr{j[2]}_lam{j[3]}"  # noqa: E731
todo = [j for j in jobs if j[0] == "sft" or not (O / f"{name(j)}.json").exists()]
report_lock, say_lock, pick, running, bad, again, procs, stop = threading.Lock(), threading.Lock(), threading.Lock(), {}, set(), set(), set(), threading.Event()


def say(*x):
    with say_lock:
        print(time.strftime("[%m-%d %H:%M:%S]"), *x, flush=True)


def command(j):
    if j[0] == "sft":
        lr, steps, bs = SFT[j[1]]
        return [sys.executable, SRC / "official.py", "sft", "--dataset", j[1], "--setting", "semi_supervised", "--binning", "standard", "--n_splits", "1", "--split_idx", "0", "--data_dir", DATA,
                "--model", "smol-360", "--lr", lr, "--exp_dir", W / f"runs/{j[1]}/seed42/sft_ref", "--max_steps", env.get("SFT_STEPS", steps), "--batch_size", bs]
    d = j[1]
    return [sys.executable, SRC / "referee.py", "--sft", sft_dir(d), "--dataset", d, "--data_dir", DATA, "--out", O, "--name", name(j), "--lr", j[2], "--lam", j[3], "--n_perm", 21, "--n_perm_mid", MID.get(d, 21), *(["--batch_size", 4] if d == "fakejob" else []), *EXTRA]


def smi(what, gpu):
    try:
        return [[x.strip() for x in q.split(",")] for q in subprocess.run(["nvidia-smi", "-i", gpu, f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()]
    except OSError:
        return []


def need(j):
    """GB dự trù cho một việc (ước lượng rộng tay). Tổng trên một GPU không vượt phần còn trống lúc bắt đầu, nên không tràn bộ nhớ."""
    return {"fakejob": 30, **dict.fromkeys(NEWS, 40)}[j[1]] if j[0] == "sft" else 45 if j[1] == "fakejob" else 25


room = {g: float(smi("memory.free", g)[0][0]) / 1024 - 10 for g in GPUS}


def report():
    r = subprocess.run([sys.executable, str(SRC / "referee_report.py"), str(O), str(ZIP), str(LOG), str(B / "output/analyze/scores")], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else "LỖI BÁO CÁO:\n" + r.stderr[-3000:]


def worker(gpu):
    while not stop.is_set():
        with pick:
            used = sum(need(x) for x, g in running.values() if g == gpu)
            j = next((j for j in todo if (j[0] == "sft" or sft_ready(j[1])) and (used == 0 or used + need(j) <= room[gpu])), None)
            if j is None:
                todo[:] = [x for x in todo if x[1] not in bad]
                if not todo:
                    return
            else:
                todo.remove(j)
                running[name(j)] = (j, gpu)
        if j is None:
            stop.wait(10)
            continue
        t, log = time.time(), O / f"{name(j)}.log"
        say(f"GPU {gpu}: bắt đầu {name(j)} (còn {len(todo)} việc chờ)")
        e = {**env, "CUDA_VISIBLE_DEVICES": gpu, "RUN_SEED": "42", "SNAP": str(W / f"snap/{j[1]}/seed42/sft_ref.pt"), "SNAP_SIG": "sft_ref", "DIAG": str(O / f"{name(j)}_diag.jsonl")}
        with open(log, "w") as f:
            p = subprocess.Popen([str(c) for c in command(j)], cwd=W, env=e, stdout=f, stderr=subprocess.STDOUT)
            procs.add(p)
            rc = p.wait()
            procs.discard(p)
        running.pop(name(j), None)
        if stop.is_set():
            return
        text = log.read_text(errors="replace").splitlines()
        if rc == 0 and j[0] == "sft":
            (W / f"runs/{j[1]}/seed42/sft_ref/DONE").write_text("ok")
            shutil.rmtree(W / f"snap/{j[1]}/seed42/sft_ref.pt_hf", ignore_errors=True)
        if rc:
            say(f"LỖI {name(j)} (mã {rc}) sau {(time.time() - t) / 60:.0f} phút:\n" + "\n".join(text[-25:]))
            if name(j) not in again:  # có thể do thiếu bộ nhớ nhất thời: chạy lại một lần
                again.add(name(j))
                with pick:
                    todo.append(j)
                say(f"{name(j)}: sẽ tự chạy lại một lần")
            else:
                bad.add(j[1] if j[0] == "sft" else name(j))
        else:
            with say_lock:
                print("\n".join(["", f"---------- {name(j)}: xong sau {(time.time() - t) / 60:.0f} phút", *[x for x in text if x.startswith("[")]]), flush=True)
            if j[0] == "run":
                with report_lock:
                    report()  # mỗi việc xong là file tải về có ngay kết quả mới


def quit_(*_):
    stop.set()
    for p in list(procs):
        try:
            p.send_signal(signal.SIGKILL)
        except OSError:
            pass
    try:  # không dùng say(): khoá có thể đang bị giữ, hoặc tee đã tắt
        os.write(1, "ĐÃ DỪNG\n".encode())
    finally:
        os._exit(143)


signal.signal(signal.SIGTERM, quit_)
signal.signal(signal.SIGINT, quit_)
O.mkdir(parents=True, exist_ok=True)
say(f"PHƯƠNG PHÁP: self-play có trọng tài là trí nhớ. {len(todo)} việc, GPU {GPUS}, {SLOTS} việc mỗi GPU. 1 seed (42). Không chạy DiSPaT.")
say("Thứ tự:", " ".join(map(name, todo)))
T = [threading.Thread(target=worker, args=(g,), daemon=True) for _ in range(SLOTS) for g in GPUS]
for i, t in enumerate(T):
    t.start()
    time.sleep(0.2)
last = tick = time.time()
while any(t.is_alive() for t in T):
    time.sleep(1)
    if time.time() - tick > 60:  # ghi mỗi phút để báo cáo biết GPU có kín không
        tick = time.time()
        with open(O / "gpu.csv", "a") as f:
            for g in GPUS:
                for x in smi("power.draw,memory.used,power.limit", g)[:1]:
                    f.write(",".join([time.strftime("%m-%d %H:%M"), g, *x, str(sum(q[1] == g for q in list(running.values())))]) + "\n")
    if time.time() - last > 600:
        last = time.time()
        g = subprocess.run(["nvidia-smi", "-i", ",".join(GPUS), "--query-gpu=index,power.draw,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else ""
        say("GPU:", g.replace("\n", " | "), "đang chạy:", ", ".join(running))
        for n in list(running):
            x = [q for q in (O / f"{n}.log").read_text(errors="replace").splitlines() if q.strip()] if (O / f"{n}.log").exists() else []
            say("   ", n, "->", x[-1][-160:] if x else "chưa có dòng nào")
print(report(), flush=True)
print(f"Tải về: #2 -f-{LOG},{ZIP} +a")
if bad:
    say("CÓ VIỆC LỖI:", *sorted(bad), "- chạy lại đúng lệnh cũ, việc đã xong được bỏ qua")
    sys.exit(1)
say("ALL DONE (referee)")
