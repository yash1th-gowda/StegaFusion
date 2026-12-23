"""
StegaFusion streaming-extraction validation (cross-platform; intended to be run on the Windows repo).

Run from anywhere:
    python windows_validate_streaming.py --repo E:\\StegaFusion --out E:\\StegaFusion_validation --reps 3

It never modifies the repository: embedding uses the production embed_spatial_video() unchanged, extraction
is timed for BOTH extract_spatial_video_legacy() and extract_spatial_video() in SEPARATE processes, and all
output goes under --out. Requires input/keys/test_aes_key.bin, the 4/8/16/32 KB payloads in
input/secret_data/scalability_test and input/cover_video/sample.mp4 (197 frames) + sample_long.mp4 (720 frames).

Peak memory: Windows = PeakWorkingSetSize (psapi.GetProcessMemoryInfo) read inside the worker process after the
call; Linux = VmHWM. Time = time.perf_counter() around the single extraction call (decode + extract + AES + write).
"""
import argparse, hashlib, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path


def peak_mb():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                               "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        k32, ps = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        pmc = PMC(); pmc.cb = ctypes.sizeof(pmc)
        if not ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return pmc.PeakWorkingSetSize / 1048576.0
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024.0


def worker(mode, repo, cover, stego, key, out):
    """One extraction in its own process; prints one RESULT_JSON line."""
    os.chdir(repo); sys.path.insert(0, repo)
    from pathlib import Path as P
    import modules.pipeline.spatial_video_pipeline as M
    got = []
    if mode == "streaming_instrumented":          # spy on the UNCHANGED primitive; untimed, packet-equality check only
        orig = M.extract_frame_packet
        def spy(*a, **k):
            r = orig(*a, **k); got.append(r); return r
        M.extract_frame_packet = spy
    fn = M.extract_spatial_video_legacy if mode == "legacy" else M.extract_spatial_video
    err, res = "", None
    t0 = time.perf_counter()
    try:
        res = fn(P(cover), P(stego), P(key), P(out))
    except BaseException as e:                     # MemoryError included
        err = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
    sec = time.perf_counter() - t0
    d = dict(mode=mode, seconds=sec, peak_mb=peak_mb(), error=err, result={k: str(v) for k, v in (res or {}).items()})
    if got:
        d["packets"] = got
    print("RESULT_JSON " + json.dumps(d))


def run_worker(mode, repo, cover, stego, key, out, timeout=3600):
    try:
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", mode, str(repo), str(cover), str(stego), str(key), str(out)],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(mode=mode, failed=True, error="TIMEOUT", returncode="TIMEOUT")
    r = next((json.loads(l[12:]) for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")), None)
    if r is None:   # process died (e.g. out-of-memory kill) before reporting
        r = dict(mode=mode, failed=True, stderr_tail=p.stderr[-400:], classification="PROCESS DIED (possible out-of-memory); NOT an algorithm failure by itself")
    r["returncode"] = p.returncode
    return r


def verify(secret, rec):
    s = Path(secret).read_bytes(); r = Path(rec).read_bytes() if Path(rec).exists() else None
    return dict(original_size=len(s), recovered_size=None if r is None else len(r), original_sha256=hashlib.sha256(s).hexdigest(),
                recovered_sha256=None if r is None else hashlib.sha256(r).hexdigest(), size_equal=r is not None and len(r) == len(s),
                sha256_equal=r is not None and hashlib.sha256(r).digest() == hashlib.sha256(s).digest(), byte_equal=r == s)


def git(repo, *a):
    try:
        return subprocess.run(["git", "-C", str(repo)] + list(a), capture_output=True, text=True).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="streaming_validation_out")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--key", default="test_aes_key.bin")
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    os.chdir(repo); sys.path.insert(0, str(repo))
    key = repo / "input" / "keys" / a.key
    sec = lambda kb: repo / "input" / "secret_data" / "scalability_test" / f"secret_{kb}kb.bin"
    cov = lambda n: repo / "input" / "cover_video" / n
    import cv2, numpy
    from modules.pipeline.spatial_video_pipeline import embed_spatial_video, create_frame_packets
    from modules.steganography.payload import create_payload_packet
    env = dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), platform=platform.platform(), python=sys.version, opencv=cv2.__version__, numpy=numpy.__version__,
               git_branch=git(repo, "branch", "--show-current"), git_commit=git(repo, "rev-parse", "HEAD"), git_status=git(repo, "status", "--short"),
               cpu_count=os.cpu_count(), peak_memory_method="Windows: PeakWorkingSetSize via psapi; Linux: VmHWM", reps=a.reps)
    for vid, n in (("sample.mp4", 197), ("sample_long.mp4", 720)):
        c = cv2.VideoCapture(str(cov(vid))); env[f"video_{vid}"] = dict(frames=int(c.get(7)), width=int(c.get(3)), height=int(c.get(4)), fps=round(c.get(5), 3), expected_frames=n); c.release()
    results = []
    for cid, vid, kb in (("V1", "sample.mp4", 4), ("V2", "sample.mp4", 8), ("V3", "sample.mp4", 16), ("V4", "sample_long.mp4", 32)):
        d = out / cid; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        stego = d / "stego.mp4"
        info = embed_spatial_video(cov(vid), sec(kb), key, stego)
        expected = create_frame_packets(create_payload_packet(info["encrypted_payload"]))
        r = dict(config=cid, video=vid, payload_kb=kb, frames_total=info["frames"], expected_packet_count=len(expected), runs={})
        for m in ("legacy", "streaming"):
            reps = []
            for k in range(a.reps):
                o = d / f"rec_{m}_{k}.bin"
                x = run_worker(m, repo, cov(vid), stego, key, o); x["verification"] = verify(sec(kb), o) if o.exists() else None; reps.append(x)
            r["runs"][m] = reps
        o = d / "rec_instr.bin"; x = run_worker("streaming_instrumented", repo, cov(vid), stego, key, o); got = x.get("packets", [])
        r["packet_check"] = dict(packets_expected=len(expected), packets_extracted=len(got), all_equal_to_embedded=(got == expected),
                                 mismatching_packets=[i for i, (p, q) in enumerate(zip(got, expected)) if p != q], extraction_error=x.get("error"))
        results.append(r)
        json.dump(dict(env=env, results=results), open(out / "validation_raw.json", "w"), indent=1)
        print(cid, "done", flush=True)
    # rejection: 32 KB on the 197-frame video must raise before any output is created
    d = out / "V5_rejection"; shutil.rmtree(d, ignore_errors=True); err = ""
    try:
        embed_spatial_video(cov("sample.mp4"), sec(32), key, d / "out" / "stego.mp4")
    except ValueError as e:
        err = str(e)
    results.append(dict(config="V5_rejection", error_first_line=err.splitlines()[0] if err else "NO ERROR RAISED", output_dir_exists=d.exists(),
                        any_file_created=bool(d.exists() and any(d.rglob("*")))))
    # UI backend path: same call and same follow-up steps as ui/stegafusion_app.py::_extract_worker (no Tk window involved)
    try:
        from ui.state import verify_recovery
        from modules.pipeline.spatial_video_pipeline import extract_spatial_video
        o = out / "V1" / "rec_ui_backend.bin"
        res = extract_spatial_video(cover_video=cov("sample.mp4"), stego_video=out / "V1" / "stego.mp4", key_file=key, output_file=o)
        v = verify_recovery(sec(4), Path(res["output_file"]))
        ui = dict(call_ok=True, result_keys=sorted(res.keys()), output_file_key_present="output_file" in res, verification_repr=repr(v)[:300])
    except Exception as e:
        ui = dict(call_ok=False, error=f"{type(e).__name__}: {e}")
    results.append(dict(config="UI_backend_path", **ui))
    json.dump(dict(env=env, results=results), open(out / "validation_raw.json", "w"), indent=1)
    # console summary
    print("\nSUMMARY (PASS requires size + SHA-256 + byte equality, all packets equal to embedded packets)")
    for r in results:
        if "runs" not in r:
            print(r["config"], {k: v for k, v in r.items() if k != "config"}); continue
        ok = lambda m: all((x.get("verification") or {}).get("byte_equal") and (x.get("verification") or {}).get("sha256_equal") and (x.get("verification") or {}).get("size_equal") for x in r["runs"][m])
        mem = lambda m: ", ".join(f"{x.get('peak_mb', float('nan')):.0f}MB/{x.get('seconds', float('nan')):.2f}s" for x in r["runs"][m])
        print(f"{r['config']} {r['payload_kb']}KB {r['video']}: packets expected={r['expected_packet_count']} extracted={r['packet_check']['packets_extracted']} equal={r['packet_check']['all_equal_to_embedded']} | legacy exact={ok('legacy')} [{mem('legacy')}] | streaming exact={ok('streaming')} [{mem('streaming')}]")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:8])
    else:
        main()
