import glob, os, re, subprocess, sys, time
SRC, O, ROOT = (os.environ['LP_SRC'], os.environ['LP_OUT'], os.environ['LP_BASE'])
PY, LIMIT = (sys.executable, 3)
SIZE = {'': 'ouro14', 'L:': 'ouro26'}
Z, H = ('m500+gsm+mdev+dev', 'mdev+dev')
log = lambda s: print(time.strftime('[%FT%TZ] ', time.gmtime()) + s, flush=True)

def name(arm, lr, seed, rows=0, kind=''):
    return f"{arm}{('' if lr == {'plain': '2e-4', 'drop': '5e-5', 'tail': '2e-4'}[arm] else 'lr' + format(float(lr), 'g'))}{(f'-{rows}' if rows else '')}{('-' + kind if kind else '')}_{seed}"

def J(arm, lr, seed, rows=0, kind='', m=''):
    return {'m': m, 'id': m + name(arm, lr, seed, rows, kind), 'arm': arm, 'lr': lr, 'seed': seed, 'rows': rows, 'kind': kind, 'n': name(arm, lr, seed, rows, kind), 'sets': H if rows else Z}
S = 25000
JOBS = [J('drop', '5e-5', 101, 0, 'c1'), J('plain', '5e-5', 101), J('drop', '5e-5', 102), J('plain', '2e-4', 102), J('plain', '5e-5', 101, S, 'c1'), *[J('drop', '5e-5', 101, S, k) for k in ('r1', 'r2', 'r8', 'r9')], *[J(a, l, b, S, k) for b, a, l, k in ((102, 'drop', '5e-5', 'c1'), (102, 'drop', '5e-5', ''), (103, 'drop', '5e-5', ''), (102, 'plain', '2e-4', ''), (102, 'plain', '2e-4', 't1'), (103, 'drop', '5e-5', 'c1'), (103, 'plain', '2e-4', ''))], J('drop', '5e-5', 102, 0, 'c1'), J('drop', '5e-5', 103, 0, 'c1'), J('drop', '5e-5', 103), J('drop', '5e-5', 101, 0, 'r1'), *[J(a, l, 101, 0, '', 'L:') for a, l in (('drop', '1e-4'), ('plain', '2e-4'))]]
WIDE = 'mm+tq+arcc+arce+hs+wg+pi+cs+ob+bq'
TU = 'he+mb+ife+' + WIDE
CHAT = [{'m': '', 'id': f'tu-{a}_{b}', 'n': f'tu-{a}_{b}', 'arm': a, 'seed': b, 'kind': 'tu', 'sets': TU} for b in (101,) for a in ('plain', 'drop')]
CHAT26 = [{**j, 'm': 'L:', 'id': 'L:' + j['id']} for j in CHAT]
BASE = {'m': '', 'id': 'base', 'n': 'base', 'kind': 'tu', 'sets': TU}
MORE = [{'m': '', 'id': f'{a}_{b}', 'n': f'{a}_{b}', 'sets': 'sv+ma+gp+as+mt'} for b, A in ((101, ('drop-c1', 'drop', 'plain', 'dropref')),) for a in A]
MORE += [{**j, 'sets': 'sv+ma+gp+as+mt'} for j in JOBS if j['m']]
MORE += [{'m': m, 'id': m + n, 'n': n, 'kind': 'tu', 'sets': WIDE} for m, n in (('', 'plain_101'), ('', 'drop_101'), ('', 'dropref_101'), ('L:', 'droplr0.0001_101'), ('L:', 'plain_101'))]
MORE += [{**BASE, 'm': 'L:', 'id': 'L:base'}]
MORE += [{'m': m, 'id': m + 'base', 'n': 'base', 'kind': 'v', 'sets': 'gsm+m500+sv+ma+gp+as+mt'} for m in ('', 'L:')]
JOBS = CHAT + [J('tail', l, 101, S) for l in ('2e-4', '1e-4', '4e-4')] + JOBS + CHAT26
GIVEN = ('r8', 'r9')
FLAG = {'c': 'cut', 'm': 'mix', 't': 'thin', 'r': 'rep'}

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
    wait = any((j['m'] for j in todo)) and (not any((n.startswith('L:') for n in R)))
    for j in todo:
        c = places([j['id']])
        if places(R) + c <= LIMIT and (j['m'] or j['kind'] == 'tu' or j['arm'] == 'tail' or (not wait) or (places(R) + c + 2 <= LIMIT)):
            return j

def key(j):
    return 'w' + j['id'] + j['sets']

def written(j):
    return all((os.path.exists(f"{O}/k/{SIZE[j['m']]}/{j['n']}_{s}_4.jsonl") for s in j['sets'].split('+')))

def main():
    T, tries, w, step, last, said = ({}, {}, None, None, 0.0, 0.0)
    one = lambda s, *n: ' '.join((f'{x}|{a}|{a}' for a in n for x in s.split('+')))
    W = [(s, f'{x}|plain_{b},drop_{b}|base,plain_{b},drop_{b}') for b in (102, 103) for s, x in ((f'q{b}', 'm500'), (f'r{b}', 'mdev'))]
    W += [('v1', one('mdev', 'drop-25000-r1_101', 'drop-25000-r2_101')), ('v2', one('mdev', 'drop-25000-r8_101', 'drop-25000-r9_101')), ('v3', one('mdev', 'drop-25000_102', 'drop-25000_103')), ('v4', one('m500+mdev', 'dropref_101')), ('v5', one('m500+mdev', 'drop-r1_101'))]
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
                step, w = ((step[2] and 'c_' + step[2]['id'], 'check', step[2]), start('c_' + step[2]['id'].replace(':', '-'), [code(step[2]), 'check'], LP_MODEL=SIZE[step[2]['m']], LP_JOBS=f"{step[2]['n']}:{step[2]['sets']}"))
            else:
                if step[1] == 'swap' and w.returncode == 0:
                    sdone.add(step[0])
                w = None
                time.sleep(30)
        ready = [j for j in [*JOBS, *([BASE] if any((saved(j) for j in CHAT)) else [])] if j not in need and (not written(j)) and (tries.get(key(j), 0) < 12)]
        if len(glob.glob(ROOT + '/x/[tuw]_*/*')) >= 29:
            x = [j for j in MORE if saved(j) and (not written(j)) and (tries.get(key(j), 0) < 6)]
            ready = sorted(ready, key=lambda j: j.get('arm') != 'tail' and 1 + bool(j.get('rows'))) + [j for j in x if j['n'].endswith('_101')] + [j for j in x if not j['n'].endswith('_101')]
        if not w and time.time() - last > 100 and (not other()):
            f, turn = (free(), turn + 1)
            if ready and f > (30000 if ready[0]['m'] else 24000) and (not (turn % 4 == 3 and any((s not in sdone and tries.get(s, 0) < 4 and have(x) for s, x in W)))):
                j, e = (ready[0], {'LP_KV': '24', 'LP_VMEM': '0.16'} if f > 45000 and places(on) >= LIMIT else {'LP_KV': '14', 'LP_VMEM': '0.14' if ready[0]['m'] else '0.1'})
                q = key(j)
                tries[q] = tries.get(q, 0) + 1
                step, w = (('w_' + j['id'], 'write', j), start('w_' + j['id'].replace(':', '-'), [code(j), 'write'], LP_MODEL=SIZE[j['m']], LP_JOBS=f"{j['n']}:{j['sets']}", **e))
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
