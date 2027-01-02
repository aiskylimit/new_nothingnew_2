import glob, os, re, subprocess, sys, time
SRC, O, ROOT = (os.environ['LP_SRC'], os.environ['LP_OUT'], os.environ['LP_BASE'])
PY, LIMIT = (sys.executable, 3)
SIZE = {'': 'ouro14', 'L:': 'ouro26'}
Z, H = ('m500+gsm+mdev+dev', 'mdev+dev')
log = lambda s: print(time.strftime('[%FT%TZ] ', time.gmtime()) + s, flush=True)

def name(arm, lr, seed, rows=0, kind=''):
    return f"{arm}{('' if lr == {'plain': '2e-4', 'drop': '5e-5', 'tail': '2e-4', 'tail2': '2e-4', 'ds': '2e-4', 'bod': '2e-4', 'ind': '2e-4', 'rl': '2e-4', 'vr': '2e-4', 'vd': '2e-4', 'st': '2e-4', 'rd': '2e-4'}[arm] else 'lr' + format(float(lr), 'g'))}{(f'-{rows}' if rows else '')}{('-' + kind if kind else '')}_{seed}"

def J(arm, lr, seed, rows=0, kind='', m=''):
    return {'m': m, 'id': m + name(arm, lr, seed, rows, kind), 'arm': arm, 'lr': lr, 'seed': seed, 'rows': rows, 'kind': kind, 'n': name(arm, lr, seed, rows, kind), 'sets': H if rows else Z}
S = 25000
LARGE = [J(a, l, 101, 0, '', 'L:') for a, l in (('drop', '1e-4'), ('plain', '2e-4'))]
WIDE = 'mm+tq+arcc+arce+hs+wg+pi+cs+ob+bq'
TU = 'he+mb+ife+' + WIDE
C = lambda a, b, m='': {'m': m, 'id': m + f'tu-{a}_{b}', 'n': f'tu-{a}_{b}', 'arm': a, 'seed': b, 'kind': 'tu', 'sets': TU}
CHAT = [C(a, 102) for a in ('plain', 'drop')]
MORE = [{**j, 'sets': 'sv+ma+gp+as+mt'} for j in LARGE[1:]] + [{'m': 'L:', 'id': j['id'], 'n': j['n'], 'kind': 'tu', 'sets': WIDE} for j in LARGE[1:]]
SHAL = [J(a, l, 101, S, k) for k in ('L2', 'L3') for a, l in (('plain', '2e-4'), ('drop', '5e-5'))]
NEXT = [J(a, l, 101, S) for l in ('2e-4', '5e-5') for a in ('ds', 'bod', 'ind')]
NEXT += [J(a, l, 101, S) for x in ((('rl', '2e-4'), ('vr', '4e-3'), ('vd', '4e-3')), (('rl', '5e-5'), ('vr', '1e-3'), ('vd', '1e-3'))) for a, l in x]
NEXT += [J('rd', l, 101, S) for l in ('1e-4', '4e-4')] + [J('st', l, 101, S) for l in ('2e-4', '5e-5')]
NEXT += [J(a, l, 101, S) for a, l in (('plain', '2e-4'), ('drop', '5e-5'))]
AT = lambda j, d: {**j, 'd': d}
X = lambda a, l: J(a, l, 101, S)
BOD = [X('bod', '5e-5'), X('bod', '2e-4')]
PD = [X('plain', '2e-4'), X('drop', '5e-5')]
FIRST = [X('rd', '1e-4'), X('st', '2e-4'), AT(BOD[0], 2), X('vd', '4e-3'), X('vr', '4e-3'), X('rl', '2e-4'), AT(BOD[1], 2), AT(PD[0], 2)]
VE = [X(a, l) for l in ('1e-3', '8e-3') for a in ('vd', 'vr')]
THEN = VE + [X('rd', '4e-4'), X('rl', '5e-5'), X('st', '5e-5'), AT(PD[1], 2)]
ST = lambda j, c: {**j, 'c': c}
Y = [J(a, l, s, S) for s in (102, 103) for a, l in (('plain', '2e-4'), ('drop', '5e-5'))]
LO = [X('vd', '5e-4'), X('vr', '5e-4'), ST(Y[2], '0.125'), ST(Y[3], '0.5'), X('plain', '2e-5'), X('drop', '2e-5'), J('vr', '1e-3', 102, S), J('vd', '1e-3', 102, S)]
FULL = [J(a, '1e-3', 101) for a in ('vd', 'vr')]
BEST = (('drop', '1.25e-5'), ('plain', '2e-5'), ('vd', '1e-3'), ('vr', '1e-3'))
SEED = [J(a, l, s) for s in (101, 102, 103) for a, l in BEST if (a[0], s) != ('v', 101)] + [J('plain', '2e-4', 103)]
LOW = [X(a, '1.25e-5') for a in ('drop', 'plain')] + [J(a, '2e-5', 102, S) for a in ('drop', 'plain')]
V2 = [J(a, '1e-3', 101, 0, '', 'L:') for a in ('vd', 'vr')]
REST = [J(a, l, 101) for a, l in (('bod', '5e-5'), ('rl', '5e-5'), ('rd', '4e-4'))]
REST2 = [J(a, l, 101, 0, '', 'L:') for a, l in (('bod', '5e-5'), ('rl', '5e-5'), ('rd', '4e-4'))]
ONE = [C('vd', 101), V2[0], V2[1], C('vr', 101), C('drop', 101, 'L:')] + REST + [C('vd', 101, 'L:'), C('vr', 101, 'L:')] + REST2 + [LARGE[1], J('st', '2e-4', 101)]
JOBS = FIRST + [ST(Y[0], '0.125'), ST(Y[1], '0.5')] + LO + [X('drop', '1e-4')] + LOW + FULL + THEN + SEED[:2] + [C('plain', 101, 'L:')] + ONE + SEED[2:]
NEW = lambda j: [{**j, 'sets': 'sv+ma+gp+as+mt'}, {'m': j['m'], 'id': j['id'], 'n': j['n'], 'kind': 'tu', 'sets': WIDE}]
TEST = lambda j: {**j, 'sets': 'gsm+m500'}
LARGE = LARGE[1:]
MORE = [i for j in FULL + SEED[:2] + V2 + REST + REST2 + [J('st', '2e-4', 101)] for i in NEW(j)] + [TEST(X(a, l)) for a, l in BEST] + [AT(X('st', '2e-4'), 8)] + [ST(PD[0], '0.125'), PD[0], ST(PD[1], '0.5')] + [AT(X(a, l), 8) for a, l in (('vd', '1e-3'), ('vr', '1e-3'), ('rd', '4e-4'), ('rl', '5e-5'))] + [ST(j, c) for c in ('0.25', '0.5', '0.125') for j in PD + Y if (j['n'][:5], c) not in (('plain', '0.125'), ('drop-', '0.5'))] + [AT(j, 3) for j in BOD] + [j for j in PD] + [AT(j, 8) for j in PD] + [AT({'m': '', 'id': 'base', 'n': 'base', 'kind': 'v', 'sets': H}, 8)] + MORE
GIVEN = ('r8', 'r9')
FLAG = {'c': 'cut', 'm': 'mix', 't': 'thin', 'r': 'rep', 'L': 'tl'}

def now():
    R = []
    for p in glob.glob('/proc/[0-9]*/cmdline'):
        try:
            a = open(p).read().split('\x00')
        except OSError:
            continue
        if len(a) > 2 and a[0].endswith('na27/bin/python') and (a[1] in ('h1.py', 'n1.py')) and ('--arm' in a):
            g = lambda k, d='': a[a.index(k) + 1] if k in a else d
            k = next((s + g('--' + f) for s, f in FLAG.items() if g('--' + f)), '')
            R.append(('L:' if g('--model') == SIZE['L:'] else '') + name(g('--arm'), g('--lr'), g('--seed'), int(g('--rows', '0')), k))
        elif len(a) > 2 and a[0].endswith('na27/bin/python') and (a[1:3] == ['tu.py', 'train']):
            R.append(('L:' if SIZE['L:'] in a else '') + f"tu-{a[a.index('--arm') + 1]}_{a[a.index('--seed') + 1]}")
    return R

def other():
    for p in glob.glob('/proc/[0-9]*/cmdline'):
        try:
            a = open(p).read().split('\x00')
        except OSError:
            continue
        if len(a) > 1 and a[0].endswith('na27/bin/python') and (a[1] in ('v.py', 'q.py') or a[1:3] in (['tu.py', 'write'], ['tu.py', 'check'])):
            return True
    return False

def free():
    return int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', os.environ['CUDA_VISIBLE_DEVICES']], capture_output=True, text=True).stdout.strip() or 0)

def start(n, cmd, **env):
    log(n)
    return subprocess.Popen([PY, *cmd], stdout=open(f'{O}/logs/{n}.log', 'a'), stderr=subprocess.STDOUT, env={**os.environ, **env})

def saved(j):
    return j['n'] == 'base' or os.path.exists(f"{SRC}/big/{SIZE[j['m']]}/{j['n']}.pt")

def places(R):
    return sum((2 if n.startswith('L:') else 1 for n in R))

def code(j):
    return 'tu.py' if j.get('kind') == 'tu' else 'v.py'

def pick(todo, R):
    wait = bool(todo and todo[0]['m']) and (not any((n.startswith('L:') for n in R)))
    for j in todo:
        c = places([j['id']])
        if places(R) + c <= LIMIT and (j['m'] or j['kind'][:1] == 'L' or (not wait) or (places(R) + c + 2 <= LIMIT)):
            return j

def key(j):
    return 'w' + j['id'] + j.get('c', '') + j['sets'] + str(j.get('d', 4))

def written(j):
    return all((os.path.exists(f"{O}/k/{SIZE[j['m']]}/{j['n']}{('_x' + j['c'] if 'c' in j else '')}_{s}_{j.get('d', 4)}.jsonl") for s in j['sets'].split('+')))

def main():
    T, tries, w, step, last, said = ({}, {}, None, None, 0.0, 0.0)
    W = []
    RAW = [O + '/raw', ROOT + '/out/r41/raw']
    have = lambda x: all((any((os.path.exists(f"{d}/{b}_{t.split('|')[0]}_4.json") for d in RAW)) for t in x.split() for b in t.split('|')[1].split(',')))
    sdone, turn = (set(), 0)
    while True:
        for n, p in list(T.items()):
            if p.poll() is not None:
                log(f'{n} rc={p.returncode}')
                del T[n]
        on, need = (now(), [j for j in JOBS if not saved(j)])
        todo = [j for j in need if (j['kind'] != 'tu' or len(glob.glob(ROOT + '/x/u_*/*')) >= 8) and j['id'] not in on and (j['id'] not in T) and (tries.get(j['id'], 0) < 3)]
        j = pick(todo, set(on) | set(T))
        if j and time.time() - last > 150 and (free() > (115000 if j['m'] else 62000)):
            tries[j['id']], last = (tries.get(j['id'], 0) + 1, time.time())
            c = [] if j['kind'] == 'tu' else [*(['n1.py', 'train'] if j['kind'] in GIVEN else ['h1.py']), '--model', SIZE[j['m']], '--sets', '', *(['--rows', str(j['rows'])] if j['rows'] else []), '--arm', j['arm'], '--lr', j['lr'], '--seed', str(j['seed']), *(['--' + FLAG[j['kind'][0]], j['kind'][1]] if j['kind'] else [])]
            if j['kind'] == 'tu':
                c = ['tu.py', 'train', *(['--model', SIZE[j['m']]] if j['m'] else []), '--arm', j['arm'], '--seed', str(j['seed'])]
            T[j['id']] = start('f_' + j['id'].replace(':', '-'), c, LP_OUT=SRC)
        if w and w.poll() is not None:
            log(f'{step[0]} rc={w.returncode}')
            if step[1] == 'write':
                step, w = ((step[2] and 'c_' + step[2]['id'], 'check', step[2]), start('c_' + step[2]['id'].replace(':', '-'), [code(step[2]), 'check'], LP_MODEL=SIZE[step[2]['m']], LP_JOBS=f"{step[2]['n']}{('@' + step[2]['c'] if 'c' in step[2] else '')}:{step[2]['sets']}", LP_LOOPS=str(step[2].get('d', 4))))
            else:
                if step[1] == 'swap' and w.returncode == 0:
                    sdone.add(step[0])
                w = None
                time.sleep(30)
        ready = [j for j in JOBS if j not in need and (not written(j)) and (tries.get(key(j), 0) < 12)]
        if len(glob.glob(ROOT + '/x/[tuw]_*/*')) >= 29:
            x = [j for j in MORE if (j['n'] != 'base' or (not j['m'] or all((written(i) for i in LARGE)))) and saved(j) and (not written(j)) and (tries.get(key(j), 0) < 6)]
            ready = sorted(ready, key=lambda j: bool(j.get('rows')) and j['kind'][:1] != 'L') + [j for j in x if j['n'].endswith('_101')] + [j for j in x if not j['n'].endswith('_101')]
        if not w and time.time() - last > 100 and (not other()):
            f, turn = (free(), turn + 1)
            if ready and f > (30000 if ready[0]['m'] else 24000) and (not (turn % 4 == 3 and any((s not in sdone and tries.get(s, 0) < 4 and have(x) for s, x in W)))):
                j, e = (ready[0], {'LP_KV': '24', 'LP_VMEM': '0.16'} if f > 45000 and places(on) >= LIMIT else {'LP_KV': '14', 'LP_VMEM': '0.14' if ready[0]['m'] else '0.1'})
                q = key(j)
                tries[q] = tries.get(q, 0) + 1
                step, w = (('w_' + j['id'], 'write', j), start('w_' + j['id'].replace(':', '-'), [code(j), 'write'], LP_MODEL=SIZE[j['m']], LP_JOBS=f"{j['n']}{('@' + j['c'] if 'c' in j else '')}:{j['sets']}", LP_LOOPS=str(j.get('d', 4)), **e))
            elif f > 24000:
                for s, x in W:
                    if s not in sdone and tries.get(s, 0) < 4 and have(x):
                        tries[s] = tries.get(s, 0) + 1
                        step, w = ((s, 'swap', None), start(s, ['q.py'], LP_SWAP=x, LP_RAW=':'.join((d for d in RAW if os.path.isdir(d))), LP_KV='14', LP_VMEM='0.1'))
                        break
        if not need and (not ready) and (not w) and (not T) and (len(sdone) == len(W)):
            break
        if not w and (not T) and (not on) and (not ready) and (not todo) and (not other()):
            log('nothing left that can run')
            break
        if time.time() - said > 1800:
            said = time.time()
            log(f"training {on} | next {[j['id'] for j in todo][:3]} | writing {(step[0] if w else '-')}")
        time.sleep(10)
    log('failed: ' + (' '.join((j['id'] for j in JOBS if not written(j))) or 'none'))
if __name__ == '__main__':
    main()
