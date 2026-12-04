#!/usr/bin/env python3
"""Copy directory trees into node-local memory (``/dev/shm``) at the start of a job, many files at a time.

    python3 experiments/sat/hpc/stage.py [--threads 16] <source> <target> [<source> <target> ...]

Why (measured on Zenith on 2026-12-04): a single read stream from the project storage gives about 67 MB/s, and the
ROCm build of torch reads several GB of libraries when it is imported. One process imported it in 3.5 to 5.5 minutes;
three processes importing it at once from the project storage had not finished after twelve minutes (pre-flight job
42532693, all three waiting on Lustre reads). So a job copies the Python environment and the data cache into memory
once, reading many files in parallel, and every worker then imports and reads from memory.

Directories are created first, symbolic links are copied as links, files are copied by a pool of threads, the largest
first. Modes and modification times are kept. Standard library only, Python 3.9 or later (the system Python of a
node runs it, before any environment is ready).
"""
import argparse
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def plan(source, target):
    """``(directories, links, files)`` to create under ``target`` for the tree at ``source``."""
    directories, links, files = [target], [], []
    for root, names, filenames in os.walk(source):
        relative = os.path.relpath(root, source)
        for name in list(names):
            path = os.path.join(root, name)
            if os.path.islink(path):   # a link to a directory is copied as a link, not followed
                links.append((path, os.path.join(target, relative, name)))
                names.remove(name)
            else:
                directories.append(os.path.join(target, relative, name))
        for name in filenames:
            path = os.path.join(root, name)
            if os.path.islink(path):
                links.append((path, os.path.join(target, relative, name)))
            else:
                files.append((os.path.getsize(path), path, os.path.join(target, relative, name)))
    return directories, links, files


def stage(pairs, threads, say=print):
    started, copied, lock = time.time(), [0, 0], threading.Lock()
    work, total = [], 0
    for source, target in pairs:
        directories, links, files = plan(source, target)
        for directory in directories:
            os.makedirs(os.path.normpath(directory), exist_ok=True)
        for path, link in links:
            if not os.path.lexists(link):
                os.symlink(os.readlink(path), link)
        work += files
        total += sum(size for size, _, _ in files)
    say(f"staging {len(work)} files, {total / 1e9:.1f} GB, with {threads} threads")
    work.sort(reverse=True)   # the largest first: they set the pace

    def copy(item):
        size, path, target = item
        shutil.copy2(path, target)
        with lock:
            copied[0] += 1
            copied[1] += size

    last = [time.time()]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for _ in pool.map(copy, work):
            if time.time() - last[0] >= 15:
                last[0] = time.time()
                say(f"  {copied[1] / 1e9:.1f}/{total / 1e9:.1f} GB, {copied[0]}/{len(work)} files, {time.time() - started:.0f} s")
    seconds = time.time() - started
    say(f"staged {total / 1e9:.1f} GB in {seconds:.0f} s ({total / 1e6 / max(seconds, 1e-9):.0f} MB/s)")
    return total, seconds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("paths", nargs="+", help="pairs: source target [source target ...]")
    args = parser.parse_args(argv)
    if len(args.paths) % 2:
        parser.error("give the paths in pairs: source target")
    pairs = list(zip(args.paths[0::2], args.paths[1::2]))
    for source, _ in pairs:
        if not os.path.isdir(source):
            parser.error(f"{source} is not a directory")
    stage(pairs, args.threads, lambda text: print(text, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
