"""Run the offline hybrid SMPL-X pipeline on every librealsense ROS 1 bag of one or more folders (searched recursively), resumable.

usage (ROS env, project venv and install/ sourced; package built WITHOUT --symlink-install):
    python tools/run_batch.py --src ~/nas/INDE/LAM/raw/rosbag --dst ~/nas/INDE/SMPL-X/LAM --work data/batch
    python tools/run_batch.py --src ~/nas/INDE/sani ~/nas/INDE/patologici --rel-to ~/nas/INDE --dst ~/nas/INDE/SMPL-X --work data/batch3
The output of a bag goes to <dst>/<path of the bag relative to --rel-to (default: its --src folder)>.npz, e.g. sani/1/aperti_dx.bag ->
<dst>/sani/1/aperti_dx.npz (+ _stamps.npy). A bag is identified by that relative path (without .bag) in --only and in done.jsonl.

Per bag: copy to local disk (the next bag is prefetched while the current one runs) -> tools/align_depth.py (depth aligned to colour)
-> `smplx_offline` node (main subject only, MediaPipe hand refinement, depth refinement, low-pass) fed by tools/bag_feeder.py at a
rate the node can follow -> tools/check_npz.py -> copy <key>.npz and <key>_stamps.npy to --dst -> delete the local files.
Progress and metrics go to <work>/done.jsonl (a bag listed there with status "ok" is skipped on the next run) and logs to <work>/logs/.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def natural(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


def run(cmd, log, timeout=None, env=None):
    with open(log, 'a') as f:
        f.write(f'\n$ {" ".join(map(str, cmd))}\n')
        f.flush()
        return subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=env, cwd=REPO).returncode


def stage(src, dst):
    tmp = dst.with_suffix('.part')
    shutil.copyfile(src, tmp)
    tmp.rename(dst)


def kill_stray_nodes():
    out = subprocess.run(['pgrep', '-f', 'lib/human_smplx_estimator/smplx_offline'], capture_output=True, text=True).stdout.split()
    for pid in out:
        try:
            os.kill(int(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def safe(key):
    return key.replace('/', '__')


def process(key, bag, work, dst, args, log):
    name = safe(key)
    t0 = time.time()
    info = dict(bag=key, status='failed')
    depth = work / f'{name}_depth.npy'
    out = work / 'out' / f'{name}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    for stale in out.parent.glob(f'{name}*'):
        stale.unlink()
    if not depth.exists():
        info['error'] = 'depth alignment failed'
        return info
    kill_stray_nodes()
    node_log = work / 'logs' / f'{name}.node.log'
    node = subprocess.Popen(
        [sys.executable, str(REPO / 'install/human_smplx_estimator/lib/human_smplx_estimator/smplx_offline'), '--ros-args',
         '-p', f'output:={out}', '-p', f'idle_timeout:={args.idle}', '-p', 'main_only:=true', '-p', 'queue_depth:=2000'],
        stdout=open(node_log, 'w'), stderr=subprocess.STDOUT, cwd=REPO, start_new_session=True)
    try:
        feed_log = work / 'logs' / f'{name}.feed.log'
        rc = run([sys.executable, 'tools/bag_feeder.py', bag, '--rate', args.rate, '--aligned-depth', depth, '--start-delay', 300],
                 feed_log, timeout=args.timeout)
        text = feed_log.read_text()
        m = re.search(r'Published (\d+) color frames', text)
        info['frames_sent'] = int(m.group(1)) if m else None
        if rc != 0 or not m:
            info['error'] = f'feeder failed (rc {rc})'
            return info
        try:
            node.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            info['error'] = 'node timeout'
            return info
    finally:
        if node.poll() is None:
            os.killpg(node.pid, signal.SIGKILL)
    nlog = node_log.read_text()
    info['node_gaps'] = (re.findall(r'(\d+) timestamp gap', nlog) or [None])[-1]
    if not out.exists():
        info['error'] = 'no output (subject never detected or refinement failed)'
        return info
    rec = out.parent / f'{name}_records.pkl'
    if rec.exists() and not args.no_records:        # per-frame data (incl. depth patches): lets the refinement be re-tuned without inference
        (work / 'records').mkdir(exist_ok=True)
        shutil.move(rec, work / 'records' / rec.name)
    chk = subprocess.run([sys.executable, 'tools/check_npz.py', out, '--stamps', str(out.with_suffix('')) + '_stamps.npy'],
                         capture_output=True, text=True, cwd=REPO)
    try:
        info['check'] = json.loads(chk.stdout.strip().splitlines()[-1])
    except Exception:
        info['check'] = dict(ok=False, errors=['check_npz produced no JSON', chk.stderr[-300:]])
    if not info['check'].get('ok'):
        info['error'] = 'validation failed: ' + '; '.join(info['check'].get('errors', []))[:300]
        if not args.copy_invalid:
            return info
    target = dst / key
    target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.npz', '_stamps.npy'):
        src_f = out.parent / f'{name}{suffix}'
        tmp = target.parent / f'{target.name}{suffix}.part'
        shutil.copyfile(src_f, tmp)
        tmp.rename(target.parent / f'{target.name}{suffix}')
    info['status'] = 'ok' if info['check'].get('ok') else 'copied_invalid'
    info['seconds'] = round(time.time() - t0)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True, nargs='+', help='folder(s) searched recursively for *.bag')
    p.add_argument('--rel-to', help='bag keys (and output sub-folders) are relative to this folder; default: the --src folder of each bag')
    p.add_argument('--dst', required=True)
    p.add_argument('--work', default='data/batch')
    p.add_argument('--only', nargs='*', help='bag keys (relative path without .bag) to process')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--rate', type=float, default=8.0, help='feeder rate (Hz); the node does about 6-8 fps with hands + MediaPipe')
    p.add_argument('--idle', type=float, default=25.0, help='node idle_timeout (s)')
    p.add_argument('--timeout', type=float, default=3 * 3600)
    p.add_argument('--copy-invalid', action='store_true', help='also copy outputs that fail check_npz.py')
    p.add_argument('--no-records', action='store_true', help='do not keep <name>_records.pkl in <work>/records/')
    p.add_argument('--lookahead', type=int, default=3, help='bags copied/aligned ahead of the one being processed')
    p.add_argument('--copy-workers', type=int, default=2, help='parallel NAS copies')
    p.add_argument('--keep-local', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    dst, work = Path(args.dst).expanduser(), (REPO / args.work).resolve()
    bags = {}                                                                 # key -> source path
    for folder in args.src:
        folder = Path(folder).expanduser()
        root = Path(args.rel_to).expanduser() if args.rel_to else folder
        for b in folder.rglob('*.bag'):
            bags[b.relative_to(root).with_suffix('').as_posix()] = b
    (work / 'logs').mkdir(parents=True, exist_ok=True)
    (work / 'stage').mkdir(exist_ok=True)
    done_file = work / 'done.jsonl'
    done = {}
    if done_file.exists():
        for line in done_file.read_text().splitlines():
            r = json.loads(line)
            done[r['bag']] = r
    names = sorted(bags, key=natural)
    if args.only:
        names = [n for n in names if n in args.only]
    todo = [n for n in names if done.get(n, {}).get('status') not in ('ok', 'copied_invalid')]
    if args.limit:
        todo = todo[:args.limit]
    print(f'{len(names)} bags, {len(todo)} to do: {todo}', flush=True)
    if args.dry_run or not todo:
        return

    staged = {}

    def prefetch(n):
        target = work / 'stage' / f'{safe(n)}.bag'
        try:
            stage(bags[n], target)
            staged[n] = None
            # depth alignment is CPU only: do it for the next bag while the GPU works on the current one
            rc = run([sys.executable, 'tools/align_depth.py', target, '--out-prefix', work / f'{safe(n)}_depth'],
                     work / 'logs' / f'{safe(n)}.log')
            if rc != 0:
                (work / f'{safe(n)}_depth.npy').unlink(missing_ok=True)
        except Exception as e:  # reported when the bag is processed
            staged[n] = repr(e)

    # copy + depth alignment of the next bags run in a small thread pool while the GPU works on the current one: the NAS copy is the
    # bottleneck (several minutes per bag), so look `--lookahead` bags ahead (disk use: ~2x the bag size each)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=args.copy_workers)
    futures = {}

    def submit(upto):
        for n in todo[:upto]:
            if n not in futures:
                futures[n] = pool.submit(prefetch, n)

    for i, name in enumerate(todo):
        submit(i + 1 + args.lookahead)
        futures[name].result()
        bag = work / 'stage' / f'{safe(name)}.bag'
        log = work / 'logs' / f'{safe(name)}.log'
        print(f'[{i + 1}/{len(todo)}] {name} ...', flush=True)
        t0 = time.time()
        if staged.get(name):
            info = dict(bag=name, status='failed', error=f'copy from NAS failed: {staged[name]}')
        else:
            try:
                info = process(name, bag, work, dst, args, log)
            except Exception as e:
                info = dict(bag=name, status='failed', error=repr(e))
        info['wall_s'] = round(time.time() - t0)
        with open(done_file, 'a') as f:
            f.write(json.dumps(info) + '\n')
        print(f'    -> {info["status"]} {info.get("error", "")} ({info["wall_s"]} s)', flush=True)
        if not args.keep_local:
            for f in [bag, work / f'{safe(name)}_depth.npy', work / f'{safe(name)}_depth_stamps.npy'] + list((work / 'out').glob(f'{safe(name)}*')):
                if f.exists():
                    f.unlink()
    print('finished', flush=True)


if __name__ == '__main__':
    main()
