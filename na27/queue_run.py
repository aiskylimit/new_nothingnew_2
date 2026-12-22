import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from common import B_CELLS_OPEN, B_CELLS_SHORT, OUT, code_digest, meta_ok, write_json
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
STOP_H = float(os.environ.get('LP_STOP_H', '19'))
GRACE_H = float(os.environ.get('LP_GRACE_H', '0.5'))
SMOKE = os.environ.get('LP_SMOKE', '')
LIMIT = os.environ.get('LP_SMOKE_LIMIT', '3') if SMOKE else ''
LIM = ['--limit', LIMIT] if SMOKE else []
DEV = ['--device', 'cpu'] if os.environ.get('LP_CPU') else []
JUDGE_BACKEND = os.environ.get('LP_JUDGE_BACKEND', 'vllm')
TEST_FAIL = set(filter(None, os.environ.get('LP_TEST_FAIL', '').split(',')))
TEST_NOOP = set(filter(None, os.environ.get('LP_TEST_NOOP', '').split(',')))
TEST_RAISE = set(filter(None, os.environ.get('LP_TEST_RAISE', '').split(',')))
LOCK = threading.RLock()
N_POPQA, N_EQ, N_PROTO, N_CROWD, N_WC, N_CUR = (12479, 4701, 980, 52, 300, 100)
JUDGE_CALLS_PER_S, JUDGE_LOAD_S = (3.0, 900)
if SMOKE and os.environ.get('LP_TEST_JUDGE_RATE'):
    JUDGE_CALLS_PER_S = float(os.environ['LP_TEST_JUDGE_RATE'])

def _deadline():
    p = os.path.join(OUT, 'manifest', 'deadline.json')
    if os.path.exists(p) and os.environ.get('LP_DEADLINE_RESET') != '1':
        d = json.load(open(p))
        if float(d.get('stop_h', STOP_H)) != STOP_H:
            raise SystemExit(f"queue: LP_STOP_H={STOP_H} differs from this RUN_ID's persisted stop_h={d['stop_h']}")
        return d['t0']
    t0 = time.time()
    write_json(p, {'t0': t0, 't0_utc': time.strftime('%FT%TZ', time.gmtime(t0)), 'stop_h': STOP_H})
    return t0
os.makedirs(os.path.join(OUT, 'manifest'), exist_ok=True)
os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
T0 = _deadline()
STOP_AT, KILL_AT = (T0 + STOP_H * 3600, T0 + (STOP_H + GRACE_H) * 3600)
RUNNING = {}
FAIL, SKIP, STATUS = ([], [], {})
CANCEL = threading.Event()

def elapsed_h():
    return (time.time() - T0) / 3600

def log(s):
    with LOCK:
        print(f"[{time.strftime('%H:%M:%S', time.gmtime())} +{elapsed_h():.2f}h] {s}", flush=True)

def record(kind, model, name, why):
    with LOCK:
        (FAIL if kind == 'fail' else SKIP).append({'model': model, 'item': name, 'why': why, 'elapsed_h': round(elapsed_h(), 3)})
        write_json(os.path.join(OUT, 'manifest', 'skipped.json'), SKIP)
        log(f"{model}/{name}: {('FAILED' if kind == 'fail' else 'SKIPPED')} ({why})")

class Stage:

    def __init__(self, name, model, argv, outputs, sealed=False, cost=None, expect=None, verdict=None):
        self.name, self.model, self.argv, self.outputs, self.sealed, self.cost = (name, model, argv, outputs, sealed, cost)
        self.expect, self.verdict = (expect or {}, verdict)

    def done(self):
        return all((meta_ok(p, self.expect) for p in self.outputs)) and (self.verdict is None or self.verdict(self))

def checks_passed(stage):
    try:
        r = json.load(open(stage.outputs[0]))
    except (OSError, json.JSONDecodeError):
        return False
    return r.get('pass') is True and r.get('model') == stage.model
EXP_ARGS = {'limit': int(LIMIT) if SMOKE else 0, 'device': 'cpu' if DEV else 'cuda'}

def b_outputs(model, dset, reps, sealed):
    cells = B_CELLS_SHORT if dset.startswith('protoqa') else B_CELLS_OPEN
    d = os.path.join(OUT, 'sealed' if sealed else '', 'B', model, dset)
    return [os.path.join(d, f'{c}.r{reps}.jsonl') for c in cells]

def j_outputs(model, dset, reps, sealed):
    d = os.path.join(OUT, 'sealed' if sealed else '', 'judge', model, dset)
    return [os.path.join(d, f'p{k}.r{reps}.jsonl') for k in (1, 2)]

def checks_stage(model):
    argv = [PY, os.path.join(HERE, 'checks.py'), '--model', model] + DEV + (['--no-bench'] if SMOKE else [])
    return Stage('checks', model, argv, [os.path.join(OUT, 'manifest', f'checks_{model}.json')], expect={'model': model, 'device': EXP_ARGS['device'], 'no_bench': bool(SMOKE)}, verdict=checks_passed)

def groups(model, judge_dir):
    A = [PY, os.path.join(HERE, 'exp_a.py'), '--model', model] + DEV + LIM
    B = [PY, os.path.join(HERE, 'exp_b.py'), '--model', model] + DEV + LIM
    J = [PY, os.path.join(HERE, 'judge_b.py'), '--model', judge_dir, '--gen', model, '--backend', JUDGE_BACKEND] + LIM
    adir, sadir = (os.path.join(OUT, 'A', model), os.path.join(OUT, 'sealed', 'A', model))

    def a(dset, st, n, sealed):
        outs = [os.path.join(sadir, f'entityq_{st}.jsonl')] if sealed else [os.path.join(adir, f'popqa_{p}_{st}.jsonl') for p in ('dev', 'test')]
        return Stage(f'a_{dset}_{st}', model, A + ['--set', dset, '--stage', st], outs, sealed, ('a_' + st, n), EXP_ARGS)

    def b(dset, reps, n, sealed=False):
        kind = 'b_short' if dset.startswith('protoqa') else 'b_open'
        return Stage(f'b_{dset}_r{reps}', model, B + ['--set', dset, '--reps', reps], b_outputs(model, dset, reps, sealed), sealed, (kind, n), {**EXP_ARGS, 'reps': reps, 'cells': ''})

    def j(dset, reps, n_resp, sealed=False):
        return Stage(f'j_{dset}_r{reps}', model, J + ['--set', dset, '--reps', reps], j_outputs(model, dset, reps, sealed), sealed, ('judge', n_resp), {'limit': EXP_ARGS['limit'], 'backend': JUDGE_BACKEND, 'reps': reps})
    G = lambda name, rank, gen, judge=None, needs=None: {'name': name, 'rank': rank, 'model': model, 'gen': gen, 'judge': judge, 'needs': needs}
    return [G('A_primary', 0, [a('popqa', 'gen', N_POPQA, False), a('popqa', 'score', N_POPQA, False)]), G('B_short_primary', 0, [b('protoqa', '0-3', N_PROTO * 4), b('protoqa_crowd', '0-7', N_CROWD * 8)]), G('B_short_r4-7', 1, [b('protoqa', '4-7', N_PROTO * 4)]), G('A_confirm', 2, [a('entityq', 'gen', N_EQ, True), a('entityq', 'score', N_EQ, True)]), G('B_wildchat_r0', 3, [b('wildchat', '0-0', N_WC)], j('wildchat', '0-0', N_WC * 8)), G('B_wildchat_r1', 4, [b('wildchat', '1-1', N_WC)], j('wildchat', '1-1', N_WC * 8), needs='B_wildchat_r0'), G('B_confirm', 5, [b('curated', '0-1', N_CUR * 2, True)], j('curated', '0-1', N_CUR * 16, True)), G('B_confirm_ext', 6, [b('curated', '2-7', N_CUR * 6, True)], j('curated', '2-7', N_CUR * 48, True), needs='B_confirm')]

def throughput(model):
    p = os.path.join(OUT, 'manifest', f'checks_{model}.json')
    try:
        return json.load(open(p)).get('throughput')
    except (OSError, json.JSONDecodeError):
        return None

def proj(stage, force=False):
    if not force and stage.done():
        return 0.0
    kind, n = stage.cost
    if kind == 'judge':
        return JUDGE_LOAD_S + n * 1.55 / JUDGE_CALLS_PER_S
    t = throughput(stage.model)
    if not t:
        return 0.0 if SMOKE else None
    per = {'a_gen': 4 * t['a_gen_d4_per_q'], 'a_score': 36 * t['a_score_per_item'], 'b_short': 8 * t['b_short_per_pair'], 'b_open': 4 * t['b_open_per_pair']}[kind]
    return n * per

def gproj(g, with_judge=True):
    parts = g['gen'] + ([g['judge']] if with_judge and g['judge'] else [])
    v, pending = ([], False)
    for st in parts:
        pending = pending or not st.done()
        v.append(proj(st, force=pending))
    return None if any((x is None for x in v)) else sum(v)

def run(stage, gpu):
    label = f'{stage.model}/{stage.name}'
    if CANCEL.is_set():
        record('fail', stage.model, stage.name, 'cancelled')
        return False
    if stage.done():
        log(f'{label}: verified outputs, not relaunched')
        return True
    if time.time() >= STOP_AT:
        record('skip', stage.model, stage.name, f'no stage starts after {STOP_H} h')
        return None
    ldir = os.path.join(OUT, 'sealed', 'logs') if stage.sealed else os.path.join(OUT, 'logs')
    os.makedirs(ldir, exist_ok=True)
    lf = os.path.join(ldir, f'{stage.model}.{stage.name}.log')
    env = dict(os.environ)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    argv = stage.argv
    if label in TEST_FAIL:
        argv = [PY, '-c', 'import sys; sys.exit(3)']
    elif label in TEST_NOOP:
        argv = [PY, '-c', 'pass']
    log(f'{label}: start gpu={gpu}')
    t = time.time()
    with open(lf, 'a') as f:
        f.write(f"==== attempt {time.strftime('%FT%TZ', time.gmtime())} code={code_digest()[:16]} ====\n")
        f.flush()
        p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE, start_new_session=True)
        with LOCK:
            RUNNING[p.pid] = label
        killed = False
        try:
            while p.poll() is None:
                if time.time() >= KILL_AT or CANCEL.is_set():
                    killed = True
                    _kill(p.pid, p)
                    break
                time.sleep(2)
            rc = p.wait()
        finally:
            with LOCK:
                RUNNING.pop(p.pid, None)
    log(f'{label}: rc={rc} {time.time() - t:.0f}s')
    if killed:
        record('fail', stage.model, stage.name, 'killed by the watchdog (hard deadline)' if not CANCEL.is_set() else 'cancelled')
        return False
    if rc != 0:
        if not stage.sealed:
            os.system(f"tail -n 25 '{lf}'")
        record('fail', stage.model, stage.name, f'exit code {rc} (log {os.path.relpath(lf, OUT)})')
        return False
    if not stage.done():
        bad = [os.path.relpath(x, OUT) for x in stage.outputs if not meta_ok(x, stage.expect)]
        record('fail', stage.model, stage.name, f"exit 0 but outputs missing, unverified or not passing: {bad or 'verdict'}")
        return False
    return True

def _kill(pgid, proc=None, wait=30):
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    t = time.time()
    while time.time() - t < wait:
        if proc is not None and proc.poll() is not None or (proc is None and pgid not in RUNNING):
            break
        time.sleep(0.5)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass

def kill_all():
    CANCEL.set()
    with LOCK:
        pids = list(RUNNING)
    for pid in pids:
        _kill(pid)

def _on_term(*_):
    if CANCEL.is_set():
        return
    kill_all()
    raise SystemExit(143)
EXT = {'commit': False}
PRIMARY_OK = {}
PRIMARY_EVT = {}
EXT_BARRIER = None
JUDGE_READY, JUDGE_FAIL = (threading.Event(), [])

def judge_pending(pend_judge, state, key, gpu):
    while pend_judge:
        g = pend_judge.pop(0)
        k = key(g)
        if g['needs'] and state.get(f"{g['model']}|{g['needs']}") != 'complete':
            state[k] = 'incomplete'
            record('skip', g['model'], g['judge'].name, f"needs {g['needs']} complete (generation and judging)")
            continue
        if not g['judge'].done():
            if not JUDGE_READY.wait(timeout=max(0.0, STOP_AT - time.time())) or JUDGE_FAIL:
                state[k] = 'incomplete'
                record('fail' if JUDGE_FAIL else 'skip', g['model'], g['judge'].name, 'judge weights unavailable' if JUDGE_FAIL else 'judge weights not ready before the stop time')
                continue
            need = proj(g['judge'])
            if elapsed_h() + need / 3600 > STOP_H:
                state[k] = 'incomplete'
                record('skip', g['model'], g['judge'].name, f'projected {need / 3600:.2f} h exceeds {STOP_H} h')
                continue
        r = run(g['judge'], gpu)
        state[k] = 'complete' if r is True else 'incomplete' if r is None else 'failed'

def lane(lid, models, gpu, judge_dir):
    state = {}
    try:
        for m in models:
            if m in TEST_RAISE:
                raise RuntimeError(f'test: injected lane crash for {m}')
        G = sorted([g for m in models for g in groups(m, judge_dir)], key=lambda g: (g['rank'], models.index(g['model'])))
        pend_judge = []
        key = lambda g: f"{g['model']}|{g['name']}"
        judged_before_ext = False
        for g in G:
            k = key(g)
            complete_already = all((x.done() for x in g['gen'] + ([g['judge']] if g['judge'] else [])))
            if g['rank'] == 6:
                if not judged_before_ext:
                    judge_pending(pend_judge, state, key, gpu)
                    judged_before_ext = True
                base_ok = state.get(f"{g['model']}|{g['needs']}") in ('admitted', 'complete')
                if not _extension_gate(lid, g, pend_judge, [x for x in G if x['rank'] == 6], base_ok, state, key):
                    state[k] = 'skipped'
                    continue
            elif complete_already:
                pass
            elif g['rank'] > 0:
                if g['needs'] and state.get(f"{g['model']}|{g['needs']}") not in ('admitted', 'complete'):
                    state[k] = 'skipped'
                    record('skip', g['model'], g['name'], f"needs {g['needs']}")
                    continue
                need = gproj(g)
                rest = sum((proj(x['judge']) or 0 for x in pend_judge))
                if need is None:
                    state[k] = 'skipped'
                    record('skip', g['model'], g['name'], 'unknown projected cost')
                    continue
                if elapsed_h() + (need + rest) / 3600 > STOP_H:
                    state[k] = 'skipped'
                    record('skip', g['model'], g['name'], f'projected {need / 3600:.2f} h + pending judges {rest / 3600:.2f} h > {STOP_H} h')
                    continue
            ok = True
            for s in g['gen']:
                r = run(s, gpu)
                if r is not True:
                    ok = 'skipped' if r is None else False
                    break
            if ok == 'skipped':
                state[k] = 'skipped'
            elif not ok:
                state[k] = 'failed'
            elif g['judge']:
                state[k] = 'admitted'
                pend_judge.append(g)
            else:
                state[k] = 'complete'
            if g['rank'] == 0 and all((state.get(key(x)) is not None for x in G if x['rank'] == 0)):
                with LOCK:
                    for m in models:
                        PRIMARY_OK[m] = all((state.get(key(x)) == 'complete' for x in G if x['rank'] == 0 and x['model'] == m))
                PRIMARY_EVT[lid].set()
        PRIMARY_EVT[lid].set()
        judge_pending(pend_judge, state, key, gpu)
    except BaseException as e:
        record('fail', ','.join(models), 'lane', f'{type(e).__name__}: {e}')
        traceback.print_exc()
    finally:
        with LOCK:
            STATUS.update(state)
        PRIMARY_EVT[lid].set()
        if EXT_BARRIER is not None and (not _lane_reached_barrier(lid)):
            EXT_BARRIER.abort()
_AT_BARRIER = set()

def _lane_reached_barrier(lid):
    with LOCK:
        return lid in _AT_BARRIER

def joint_decision(votes, elapsed):
    if not votes or not all((v['eligible'] for v in votes.values())):
        return False
    if all((v['done'] for v in votes.values())):
        return True
    needs = [v['need'] for v in votes.values() if not v['done']]
    return all((x is not None for x in needs)) and elapsed + max(needs) / 3600 <= STOP_H

def _barrier_action():
    DECISION['ext'] = joint_decision(VOTES, elapsed_h())
    write_json(os.path.join(OUT, 'manifest', f"extension_runtime_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"), {'decision': DECISION['ext'], 'elapsed_h': round(elapsed_h(), 4), 'votes': {str(k): v for k, v in VOTES.items()}})

def vote_and_wait(lid, vote):
    with LOCK:
        _AT_BARRIER.add(lid)
        VOTES[lid] = vote
    try:
        EXT_BARRIER.wait(timeout=max(0.0, STOP_AT - time.time()) + 300)
    except threading.BrokenBarrierError:
        return None
    return DECISION['ext']

def _extension_gate(lid, g, pend_judge, lane_ext, base_ok, state, key):
    if lid in DECIDED:
        if not DECIDED[lid]:
            record('skip', g['model'], g['name'], 'joint extension decision: no')
        return DECIDED[lid]
    DECIDED[lid] = False
    if not EXT['commit']:
        record('skip', g['model'], g['name'], 'extension not committed (throughput rule)')
        return False
    for e in PRIMARY_EVT.values():
        e.wait(timeout=max(0.0, STOP_AT - time.time()))
    if not all((PRIMARY_OK.get(m, False) for m in MODELS_OK)):
        record('skip', g['model'], g['name'], "not every model's required groups succeeded")
        return False
    done = all((s.done() for x in lane_ext for s in x['gen'] + [x['judge']]))
    v = [gproj(x) for x in lane_ext]
    need = None if any((x is None for x in v)) else sum(v) + sum((proj(x['judge']) or 0 for x in pend_judge))
    bases = all((state.get(f"{x['model']}|{x['needs']}") in ('admitted', 'complete') for x in lane_ext))
    d = vote_and_wait(lid, {'eligible': bool(bases and base_ok), 'done': done, 'need': need})
    if d is None:
        record('skip', g['model'], g['name'], 'another lane did not reach the joint extension decision')
        return False
    if not d:
        record('skip', g['model'], g['name'], f'joint extension admission failed (votes {VOTES})')
        return False
    DECIDED[lid] = True
    return True
DECISION = {'ext': False}
VOTES, DECIDED = ({}, {})
MODELS_OK = []

def outcomes_exist():
    for sub in ('A', 'B', 'judge', 'sealed'):
        for d, _, fs in os.walk(os.path.join(OUT, sub)):
            if any((f.endswith('.jsonl') for f in fs)):
                return True
    return False

def decide_extension(lanes, all_checks_ok):
    p = os.path.join(OUT, 'manifest', 'extension.json')
    if os.path.exists(p):
        d = json.load(open(p))
        log(f"extension decision reused: commit={d['commit_curated_r2_7']}")
        return d['commit_curated_r2_7']
    tot = {}
    for lid, models, _ in lanes:
        s = 0.0
        for m in models:
            for g in groups(m, ''):
                v = gproj(g)
                s = None if s is None or v is None else s + v
        tot[lid] = None if s is None else s / 3600
    known = bool(tot) and all((v is not None for v in tot.values()))
    worst = max(tot.values()) if known else None
    prior = outcomes_exist()
    commit = bool(all_checks_ok and known and (not prior) and (not SMOKE or os.environ.get('LP_SMOKE_EXT') == '1') and (elapsed_h() + 1.25 * worst + 0.5 <= STOP_H))
    why = 'checks failed for a model' if not all_checks_ok else 'unknown projected cost' if not known else 'experiment outputs already existed' if prior else 'rule evaluated'
    write_json(p, {'commit_curated_r2_7': commit, 'reason': why, 'projected_lane_hours': tot, 'elapsed_h_at_decision': round(elapsed_h(), 3), 'code': code_digest(), 'rule': 'elapsed + 1.25 x projected remaining work of the slowest lane (incl. extension and judging) + 0.5 h margin <= LP_STOP_H; decided once from check throughput, before any outcome exists'})
    log(f'extension decision: commit={commit} ({why}) projected lane hours={tot}')
    return commit

def download_judge():
    try:
        if SMOKE and os.environ.get('LP_TEST_JUDGE_UNAVAILABLE'):
            JUDGE_FAIL.append('test: judge weights unavailable')
            return
        if JUDGE_BACKEND == 'fake':
            return
        while not CANCEL.is_set() and time.time() < STOP_AT:
            with open(os.path.join(OUT, 'logs', 'judge_files.log'), 'a') as f:
                rc = subprocess.run([PY, os.path.join(HERE, 'verify.py'), 'judge'], stdout=f, stderr=subprocess.STDOUT, cwd=HERE).returncode
            if rc == 0:
                log('judge files ready')
                return
            CANCEL.wait(60)
        JUDGE_FAIL.append('judge files not ready before the stop time')
    except BaseException as e:
        JUDGE_FAIL.append(f'{type(e).__name__}: {e}')
    finally:
        JUDGE_READY.set()

def required_matrix(models, judge_dir):
    bad = [f'{m}/checks' for m in models if not checks_stage(m).done()]
    for m in models:
        for g in groups(m, judge_dir):
            if g['rank'] == 0:
                bad += [f'{m}/{s.name}' for s in g['gen'] if not s.done()]
    return bad

def write_attempt_manifest(plan, models, judge_dir):
    from common import sha_file
    ts = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    write_json(os.path.join(OUT, 'manifest', 'attempts', f'{ts}_queue.json'), {'utc': ts, 'queue_sha256': sha_file(os.path.abspath(__file__)), 'code_digest': code_digest(), 't0': T0, 'stop_h': STOP_H, 'grace_h': GRACE_H, 'lanes': [[lid, ms, g] for lid, ms, g in plan], 'groups': [{'model': m, 'name': g['name'], 'rank': g['rank'], 'needs': g['needs'], 'stages': [{'name': s.name, 'argv': s.argv[1:], 'outputs': [os.path.relpath(o, OUT) for o in s.outputs]} for s in g['gen'] + ([g['judge']] if g['judge'] else [])]} for m in models for g in groups(m, judge_dir)], 'env': {k: os.environ.get(k, '') for k in ('LP_STOP_H', 'LP_GRACE_H', 'LP_SMOKE', 'LP_SMOKE_LIMIT', 'LP_CPU', 'LP_JUDGE_BACKEND', 'LP_KV_TOKENS', 'LP_LANES', 'CUDA_VISIBLE_DEVICES')}})

def main():
    global EXT_BARRIER
    if JUDGE_BACKEND == 'fake' and (not SMOKE):
        raise SystemExit('queue: LP_JUDGE_BACKEND=fake is for smoke tests only')
    signal.signal(signal.SIGTERM, _on_term)
    gpus = [g for g in (os.environ.get('LP_LANES') or os.environ.get('CUDA_VISIBLE_DEVICES', '')).split(',') if g != '']
    if not gpus and (not DEV):
        out = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], capture_output=True, text=True)
        gpus = [x.strip() for x in out.stdout.split() if x.strip().isdigit()]
    models = ['ouro26', 'ouro14']
    judge_dir = os.path.join(os.environ.get('LP_BASE', os.path.join(HERE, 'work')), 'models', 'judge')
    if SMOKE and os.environ.get('LP_SMOKE_JUDGE'):
        judge_dir = os.environ['LP_SMOKE_JUDGE']
    plan = [(0, [models[0]], gpus[0]), (1, [models[1]], gpus[1])] if len(gpus) >= 2 else [(0, models, gpus[0] if gpus else None)]
    log(f"queue start: lanes={[(m, g) for _, m, g in plan]} t0={time.strftime('%FT%TZ', time.gmtime(T0))} stop at {STOP_H} h, kill at {STOP_H + GRACE_H} h, smoke={bool(SMOKE)} code={code_digest()[:16]}")
    write_attempt_manifest(plan, models, judge_dir)
    dl = threading.Thread(target=download_judge, daemon=True)
    dl.start()
    try:
        res = {}

        def chk(ms, gpu):
            for m in ms:
                try:
                    res[m] = run(checks_stage(m), gpu)
                except BaseException as e:
                    record('fail', m, 'checks', f'{type(e).__name__}: {e}')
                    res[m] = False
        th = [threading.Thread(target=chk, args=(ms, g)) for _, ms, g in plan]
        [t.start() for t in th]
        [t.join() for t in th]
        MODELS_OK.extend((m for m in models if res.get(m)))
        for m in models:
            if not res.get(m):
                log(f'{m}: checks failed, no further work for this model')
        lanes = [(lid, [m for m in ms if m in MODELS_OK], g) for lid, ms, g in plan]
        lanes = [x for x in lanes if x[1]]
        EXT['commit'] = decide_extension(lanes, len(MODELS_OK) == len(models)) if lanes else False
        EXT_BARRIER = threading.Barrier(max(1, len(lanes)), action=_barrier_action)
        for lid, _, _ in lanes:
            PRIMARY_EVT[lid] = threading.Event()
        th = [threading.Thread(target=lane, args=(lid, ms, g, judge_dir)) for lid, ms, g in lanes]
        [t.start() for t in th]
        [t.join() for t in th]
    except BaseException as e:
        record('fail', '-', 'queue', f'{type(e).__name__}: {e}')
        traceback.print_exc()
        kill_all()
    kill_all()
    bad = required_matrix(models, judge_dir)
    for b in bad:
        record('fail', b.split('/')[0], b.split('/')[1], 'required output missing at the end')
    ok = not FAIL
    write_json(os.path.join(OUT, 'manifest', 'queue_end.json'), {'ok': ok, 'failures': FAIL, 'skipped': SKIP, 'groups': STATUS, 'elapsed_h': round(elapsed_h(), 3), 'extension_committed': EXT['commit'], 'code': code_digest()})
    log(f'queue end: ok={ok} failures={len(FAIL)} skipped={len(SKIP)}')
    sys.exit(0 if ok else 1)
if __name__ == '__main__':
    main()
