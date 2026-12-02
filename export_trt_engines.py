#!/usr/bin/env python3
"""Rebuild TensorRT FP16 engines for every .pt in weights/ using THIS device's TensorRT.

TensorRT engine files are not portable across TensorRT versions or devices, so
engines built elsewhere (or before a JetPack upgrade) load as None, which shows
up in the GUI as:
    'NoneType' object has no attribute 'create_execution_context'

Robustness (8 GB Orin Nano shares RAM with the desktop):
  * each model is exported in a SEPARATE child process, so TRT builder + torch
    memory is released between models and one bad model cannot kill the run
  * workspace is 2 GB instead of 4 GB to keep peak RAM lower
  * each model is retried once, and finished engines are skipped -> resumable

Usage:
    ~/yolo-env/bin/python export_trt_engines.py            # FP16 only
    ~/yolo-env/bin/python export_trt_engines.py --fp32     # FP16 + FP32
"""
import subprocess
import sys
import time
from pathlib import Path

W = Path("weights")
HERE = Path(__file__).resolve()
WORKSPACE = 2


def stamp(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def build_one(pt_str, half):
    from ultralytics import YOLO

    pt = Path(pt_str)
    name = pt.stem
    out = W / (f"{name}-fp16.engine" if half else f"{name}-fp32.engine")
    t0 = time.time()
    YOLO(str(pt)).export(format="engine", half=half, int8=False, device=0,
                         workspace=WORKSPACE, simplify=True)
    built = W / f"{name}.engine"
    if built.exists():
        built.rename(out)
    return f"{out.name} ({out.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s)"


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--single":
        try:
            print(f"CHILD OK {build_one(sys.argv[2], sys.argv[3] == '1')}", flush=True)
            return 0
        except Exception as e:
            print(f"CHILD FAILED {sys.argv[2]}: {e}", flush=True)
            return 1

    want_fp32 = "--fp32" in sys.argv
    pts = sorted(W.glob("*.pt"), key=lambda p: (0 if "yolo26" in p.stem else 1, p.stem))
    stamp(f"=== run start: {len(pts)} models, workspace={WORKSPACE}GB, fp32={want_fp32} ===")

    for i, pt in enumerate(pts, 1):
        jobs = [True] + ([False] if want_fp32 else [])
        for half in jobs:
            out_name = f"{pt.stem}-{('fp16' if half else 'fp32')}.engine"
            if (W / out_name).exists():
                stamp(f"[{i}/{len(pts)}] skip {out_name} (exists)")
                continue
            done = False
            for attempt in (1, 2):
                stamp(f"[{i}/{len(pts)}] building {out_name} (attempt {attempt})")
                rc = subprocess.run(
                    [sys.executable, str(HERE), "--single", str(pt), "1" if half else "0"],
                ).returncode
                if rc == 0 and (W / out_name).exists():
                    stamp(f"[{i}/{len(pts)}] OK {out_name} "
                          f"({(W / out_name).stat().st_size / 1e6:.1f} MB)")
                    done = True
                    break
                time.sleep(5)
            if not done:
                stamp(f"[{i}/{len(pts)}] FAILED {out_name}")

    stamp("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())