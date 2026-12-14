#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Giles Hamlin
"""
umtop — unified-memory top for AMD Ryzen AI Max (Strix Halo) boxes.

An htop-style console monitor focused on what matters when running LLMs on an
APU with unified memory: how much of the shared pool the GPU has grabbed
(VRAM carve-out + GTT), how busy the GPU/NPU/CPU are, clocks, temperature,
power, token rates of the LLM servers, and which processes own the GPU memory.

Zero dependencies beyond the Python standard library. Reads:
  /sys/class/drm/card*/device/{mem_info_*,gpu_busy_percent,pp_dpm_*,hwmon}
  /sys/class/drm/card*/device/gpu_metrics   (package / GPU / CPU-core power)
  /proc/<pid>/fdinfo/*            (per-process GPU memory + engine time)
  /sys/class/accel/accel*         (amdxdna NPU presence)
  http://127.0.0.1:11434/api/ps   (Ollama loaded models, if running)
  http://127.0.0.1:<port>/slots   (llama-server slots, ports auto-discovered)
  http://127.0.0.1:<port>/metrics (llama-server token rates; needs --metrics)

Keys:  F10/q quit   F7/F8 or +/- sampling interval   F2/a all/AI processes
       F3/o toggle ollama/llama-server polling   F1/? help
"""
__version__ = "0.1.0"

import argparse
import curses
import json
import math
import os
import random
import re
import struct
import threading
import time
import urllib.request
from collections import deque

GIB = 1024 ** 3
MIB = 1024 ** 2

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, ValueError):
        return default


def read_int(path, default=0):
    v = read(path)
    if v is None:
        return default
    try:
        return int(v.split()[0])
    except ValueError:
        return default


def fmt_mem(nbytes, prec=1):
    """GiB with `prec` decimals from 1 GiB up, whole MiB below that."""
    n = float(nbytes)
    if round(abs(n) / MIB) < 1024:
        return f"{n / MIB:.0f}M"
    return f"{n / GIB:.{prec}f}G"


def gib(nbytes):
    return nbytes / GIB


def nice_ceil(v):
    """Round a graph maximum up to a tidy axis value."""
    for m in (10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400, 500, 750, 1000):
        if v <= m:
            return m
    return int(math.ceil(v / 500.0) * 500)


def alloc_units(sizes, units, keep=()):
    """Split `units` between segments in proportion to `sizes`, summing exactly.

    Segments listed in `keep` get at least one unit when non-zero, so a small
    segment never disappears.
    """
    tot = sum(sizes)
    if tot <= 0:
        return [0] * (len(sizes) - 1) + [units]
    raw = [sz / tot * units for sz in sizes]
    out = [int(r) for r in raw]
    for i in keep:
        if sizes[i] > 0 and out[i] == 0:
            out[i] = 1
    diff = units - sum(out)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - int(raw[i]), reverse=True)
    j = 0
    while diff > 0:
        out[order[j % len(order)]] += 1
        diff -= 1
        j += 1
    while diff < 0:
        out[out.index(max(out))] -= 1
        diff += 1
    return out


AI_PROC_RE = re.compile(
    r"(ollama|llama|vllm|sglang|lmstudio|lm-studio|koboldcpp|text-generation|"
    r"tgi|whisper|stable-diffusion|comfy|invokeai|mlc|exllama|tabby|aphrodite|"
    r"localai|jan|gpt4all|mistral|llamafile|rocm|hip|torch|python.*(train|infer)|"
    r"openvino|onnx|xrt|ryzen|lemonade|gaia)",
    re.I,
)

GPU_NAMES = {
    0x1586: "Radeon 8060S (Strix Halo gfx1151)",
    0x1585: "Radeon 8050S (Strix Halo gfx1151)",
    0x150E: "Radeon 890M (Strix Point gfx1150)",
    0x1114: "Radeon 880M (Strix Point gfx1150)",
    0x15BF: "Radeon 780M (Phoenix gfx1103)",
    0x15C8: "Radeon 760M (Phoenix gfx1103)",
}

# struct gpu_metrics_v3_0 (drivers/gpu/drm/amd/include/kgd_pp_interface.h) up
# to average_all_core_power, native alignment: header, 49 u16 of temperatures
# and activity, u64 clock counter, then the power block in mW.
GPU_METRICS_V3 = "@HBB49HQIHIIII"
GM3_SOCKET, GM3_GFX, GM3_ALL_CORE = 53, 56, 58

# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------

class Sampler:
    """Collects one snapshot per tick from sysfs/procfs."""

    def __init__(self, poll_llm=True, llama_ports=None):
        self.llama_ports = llama_ports  # None = auto-discover
        self.gpu_dev = None        # /sys/class/drm/cardN/device
        self.hwmon = None
        self.npu_dev = None
        self.gpu_name = "no amdgpu device found"
        self.cpu_name = self._cpu_name()
        self.poll_llm = poll_llm
        self._prev_cpu = None
        self._prev_fd = {}         # pid -> (t, gfx_ns, compute_ns)
        self._llm = {"ollama": None, "llama": None, "ollama_runners": [], "t": 0}
        self._llm_lock = threading.Lock()
        self._tok = {}             # port -> token-rate tracking state
        self._model_names = {}     # port -> (t, name)
        self._port_pid = {}        # port -> llama-server pid
        self._discover()
        if poll_llm:
            threading.Thread(target=self._llm_loop, daemon=True).start()

    # -- discovery ---------------------------------------------------------
    def _discover(self):
        for card in sorted(os.listdir("/sys/class/drm") if os.path.isdir("/sys/class/drm") else []):
            if not re.fullmatch(r"card\d+", card):
                continue
            dev = f"/sys/class/drm/{card}/device"
            uevent = read(f"{dev}/uevent", "") or ""
            if "DRIVER=amdgpu" in uevent:
                self.gpu_dev = dev
                break
        if self.gpu_dev:
            did = read(f"{self.gpu_dev}/device", "0x0")
            try:
                did_i = int(did, 16)
            except ValueError:
                did_i = 0
            pname = read(f"{self.gpu_dev}/product_name")
            m = re.search(r"w/\s*(Radeon\s+\S+)", self.cpu_name)
            self.gpu_name = pname or (m.group(1) if m else None) or GPU_NAMES.get(did_i, f"amdgpu {did}")
            hw = f"{self.gpu_dev}/hwmon"
            if os.path.isdir(hw):
                for h in os.listdir(hw):
                    self.hwmon = f"{hw}/{h}"
                    break
        # NPU (amdxdna exposes an accel device)
        if os.path.isdir("/sys/class/accel"):
            for a in sorted(os.listdir("/sys/class/accel")):
                ue = read(f"/sys/class/accel/{a}/device/uevent", "") or ""
                if "amdxdna" in ue:
                    self.npu_dev = f"/sys/class/accel/{a}"
                    break

    @staticmethod
    def _cpu_name():
        for line in (read("/proc/cpuinfo", "") or "").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
        return "unknown CPU"

    # -- LLM server polling (background thread, never blocks the UI) -------
    def _llm_loop(self):
        while True:
            if self.poll_llm:
                o = self._http_json("http://127.0.0.1:11434/api/ps")
                ports, runner_ports = self._llama_ports()
                llama = []
                for port in ports:
                    sl = self._http_json(f"http://127.0.0.1:{port}/slots")
                    if not isinstance(sl, list):
                        sl = None
                    met = self._metrics(port)
                    if sl is None and met is None:
                        continue
                    llama.append({"port": port, "pid": self._port_pid.get(port), "slots": sl or [],
                                  "model": self._llama_model_name(port),
                                  "tok": self._tok_update(port, sl, met, time.time())})
                # ollama's own runners: they never get --metrics, but their
                # /slots carries n_decoded, which is enough for a live gen rate
                rtok = []
                for port in runner_ports:
                    sl = self._http_json(f"http://127.0.0.1:{port}/slots")
                    if not isinstance(sl, list):
                        sl = None
                    met = self._metrics(port)
                    pid = self._port_pid.get(port)
                    rtok.append({"port": port, "pid": pid, "digest": self._runner_digest(pid),
                                 "slots": sl or [],
                                 "tok": self._tok_update(port, sl, met, time.time())
                                 if (sl is not None or met is not None) else None})
                with self._llm_lock:
                    self._llm = {"ollama": o, "llama": llama, "ollama_runners": rtok, "t": time.time()}
            time.sleep(1.0)

    @staticmethod
    def _runner_digest(pid):
        """sha256 of the model blob an ollama runner was started with, which
        matches the digest /api/ps reports for that model."""
        if pid is None:
            return None
        args = (read(f"/proc/{pid}/cmdline", "") or "").split("\0")
        for i, a in enumerate(args):
            path = args[i + 1] if a == "--model" and i + 1 < len(args) else (a[8:] if a.startswith("--model=") else "")
            m = re.search(r"sha256[-:]([0-9a-f]{64})", path)
            if m:
                return m.group(1)
        return None

    def _metrics(self, port):
        """llama-server Prometheus metrics as {name: value}, or None."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=0.5) as r:
                txt = r.read().decode(errors="replace")
        except Exception:
            return None
        if "llamacpp:" not in txt:
            return None
        out = {}
        for line in txt.splitlines():
            if not line or line.startswith("#"):
                continue
            k, _, v = line.rpartition(" ")
            try:
                out[k.split("{")[0].split(":")[-1]] = float(v)
            except ValueError:
                pass
        return out

    @staticmethod
    def _n_decoded(slot):
        nt = slot.get("next_token")
        if isinstance(nt, list):
            nt = nt[0] if nt else None
        if isinstance(nt, dict) and "n_decoded" in nt:
            return nt["n_decoded"]
        return slot.get("n_decoded")

    def _tok_update(self, port, slots, met, now):
        """Token rates for one server.

        /metrics counters only move when a request finishes a phase, so the
        delta between two polls is the last request's tokens and seconds.
        While a slot is generating, the live rate comes from its n_decoded.
        """
        st = self._tok.setdefault(port, {
            "pp": None, "gen": None, "ttft": None, "ttft_approx": False,
            "queue": None, "live": False, "metrics": False, "prev": None, "slots": {}})
        st["metrics"] = met is not None
        if met is not None:
            prev = st["prev"]
            if prev is None:
                # first poll: seed with the server's own running averages
                st["pp"] = met.get("prompt_tokens_seconds") or None
                st["gen"] = met.get("predicted_tokens_seconds") or None
            else:
                d_tok = met.get("prompt_tokens_total", 0) - prev.get("prompt_tokens_total", 0)
                d_sec = met.get("prompt_seconds_total", 0) - prev.get("prompt_seconds_total", 0)
                if d_tok > 0 and d_sec > 0:
                    st["pp"] = d_tok / d_sec
                    st["ttft"], st["ttft_approx"] = d_sec, False
                d_tok = met.get("tokens_predicted_total", 0) - prev.get("tokens_predicted_total", 0)
                d_sec = met.get("tokens_predicted_seconds_total", 0) - prev.get("tokens_predicted_seconds_total", 0)
                if d_tok > 0 and d_sec > 0:
                    st["gen"] = d_tok / d_sec
            st["prev"] = met
            q = met.get("requests_deferred")
            st["queue"] = int(q) if q is not None else None
        live_rate, live = 0.0, False
        for sl in slots or []:
            sid = sl.get("id")
            nd = self._n_decoded(sl)
            proc = bool(sl.get("is_processing"))
            task = sl.get("id_task")
            ps = st["slots"].get(sid)
            start = first = None
            if ps:
                fresh = proc and (not ps["proc"] or task != ps["task"])
                if fresh:
                    start = now
                elif proc:
                    start, first = ps["start"], ps["first"]
                    if nd is not None and ps["nd"] and nd > ps["nd"] and now > ps["t"]:
                        live_rate += (nd - ps["nd"]) / (now - ps["t"])
                        live = True
                if proc and start and first is None and nd:
                    first = now
                    if met is None:        # no metrics: poll-resolution estimate
                        st["ttft"], st["ttft_approx"] = now - start, True
            st["slots"][sid] = {"proc": proc, "task": task, "nd": nd or 0, "t": now, "start": start, "first": first}
        if live:
            st["gen"] = live_rate
        st["live"] = live
        return {k: st[k] for k in ("pp", "gen", "ttft", "ttft_approx", "queue", "live", "metrics")}

    def _llama_model_name(self, port):
        """Model name from llama-server /props (model_path) or /v1/models."""
        cached = self._model_names.get(port)
        if cached and time.time() - cached[0] < 30:
            return cached[1]
        name = None
        pr = self._http_json(f"http://127.0.0.1:{port}/props")
        if isinstance(pr, dict):
            mp = pr.get("model_path") or pr.get("model_alias")
            if mp:
                name = os.path.basename(mp)
        if not name:
            mo = self._http_json(f"http://127.0.0.1:{port}/v1/models")
            if isinstance(mo, dict) and mo.get("data"):
                names = [os.path.basename(str(m.get("id", ""))) for m in mo["data"]]
                name = ", ".join(n for n in names if n) or None
        self._model_names[port] = (time.time(), name)
        return name

    def _llama_ports(self):
        """TCP ports llama-server processes listen on: (standalone, ollama runners).

        Ollama's runner children also listen, but their /slots is not useful
        (ollama reports via /api/ps), so they are returned separately.
        """
        self._port_pid = {}
        inode_port = {}
        for fn in ("/proc/net/tcp", "/proc/net/tcp6"):
            for line in (read(fn, "") or "").splitlines()[1:]:
                f = line.split()
                if len(f) > 9 and f[3] == "0A":           # LISTEN
                    try:
                        inode_port[f[9]] = int(f[1].rsplit(":", 1)[1], 16)
                    except ValueError:
                        pass
        ports, runners = set(), set()
        for pid in os.listdir("/proc"):
            if not pid.isdigit() or read(f"/proc/{pid}/comm", "") != "llama-server":
                continue
            st = read(f"/proc/{pid}/stat", "") or ""
            try:
                ppid = st[st.rindex(")") + 2:].split()[1]
            except (ValueError, IndexError):
                ppid = "0"
            dest = runners if read(f"/proc/{ppid}/comm", "") == "ollama" else ports
            before = set(dest)
            try:
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    t = os.readlink(f"/proc/{pid}/fd/{fd}")
                    if t.startswith("socket:["):
                        ino = t[8:-1]
                        if ino in inode_port:
                            dest.add(inode_port[ino])
            except OSError:
                # another user's process (e.g. the ollama service): fds are
                # private, but the cmdline is world-readable
                args = (read(f"/proc/{pid}/cmdline", "") or "").split("\0")
                for i, a in enumerate(args):
                    if a == "--port" and i + 1 < len(args) and args[i + 1].isdigit():
                        dest.add(int(args[i + 1]))
                    elif a.startswith("--port=") and a[7:].isdigit():
                        dest.add(int(a[7:]))
            for port in set(dest) - before:
                self._port_pid[port] = int(pid)
        if self.llama_ports is not None:          # explicit ports: still map pids if we can
            return list(self.llama_ports), []
        return sorted(ports), sorted(runners)

    @staticmethod
    def _http_json(url):
        try:
            with urllib.request.urlopen(url, timeout=0.5) as r:
                return json.loads(r.read().decode())
        except Exception:
            return None

    # -- per-tick collection -----------------------------------------------
    def sample(self):
        now = time.time()
        s = {"t": now}
        s.update(self._meminfo())
        s.update(self._gpu())
        s.update(self._cpu())
        s["npu"] = self._npu()
        s["procs"] = self._procs(now)
        with self._llm_lock:
            s["llm"] = dict(self._llm)
        return s

    def sample_mem(self):
        """Cheap memory-only sample, taken every animation frame."""
        m = self._meminfo()
        if self.gpu_dev:
            m["vram_used"] = read_int(f"{self.gpu_dev}/mem_info_vram_used")
            m["gtt_used"] = read_int(f"{self.gpu_dev}/mem_info_gtt_used")
        return m

    def _meminfo(self):
        m = {}
        for line in (read("/proc/meminfo", "") or "").splitlines():
            k, _, v = line.partition(":")
            m[k] = int(v.split()[0]) * 1024 if v.strip() else 0
        total = m.get("MemTotal", 0)
        avail = m.get("MemAvailable", 0)
        return {
            "mem_total": total,
            "mem_avail": avail,
            "mem_used": total - avail,
            "mem_cache": m.get("Cached", 0) + m.get("Buffers", 0) + m.get("SReclaimable", 0),
            "mem_free": m.get("MemFree", 0),
            "swap_total": m.get("SwapTotal", 0),
            "swap_used": m.get("SwapTotal", 0) - m.get("SwapFree", 0),
            "hugepages": m.get("HugePages_Total", 0) * m.get("Hugepagesize", 0),
        }

    def _gpu_metrics(self):
        """Package / GPU / CPU-core power in W from the gpu_metrics table."""
        try:
            with open(f"{self.gpu_dev}/gpu_metrics", "rb") as f:
                b = f.read()
        except OSError:
            return {}
        if len(b) < struct.calcsize(GPU_METRICS_V3) or b[2] != 3:
            return {}       # only the v3.x APU layout is decoded
        f = struct.unpack_from(GPU_METRICS_V3, b)

        def watts(v):
            return None if v == 0xFFFFFFFF else v / 1000.0

        return {"pkg": watts(f[GM3_SOCKET]), "gpu": watts(f[GM3_GFX]), "cpu": watts(f[GM3_ALL_CORE])}

    def _gpu(self):
        d = self.gpu_dev
        if not d:
            return {"gpu": None}
        g = {
            "vram_total": read_int(f"{d}/mem_info_vram_total"),
            "vram_used": read_int(f"{d}/mem_info_vram_used"),
            "gtt_total": read_int(f"{d}/mem_info_gtt_total"),
            "gtt_used": read_int(f"{d}/mem_info_gtt_used"),
            "vis_vram_used": read_int(f"{d}/mem_info_vis_vram_used"),
            "busy": read_int(f"{d}/gpu_busy_percent", -1),
            "sclk": self._dpm_current(f"{d}/pp_dpm_sclk"),
            "mclk": self._dpm_current(f"{d}/pp_dpm_mclk"),
            "fclk": self._dpm_current(f"{d}/pp_dpm_fclk"),
            "temp": None, "temp_mem": None,
            "link": f"{read(f'{d}/current_link_speed', '?')} x{read(f'{d}/current_link_width', '?')}",
        }
        pm = self._gpu_metrics()
        g["power"] = pm.get("gpu")           # GPU only
        g["pkg_power"] = pm.get("pkg")       # whole package (PPT)
        g["cpu_power"] = pm.get("cpu")       # all CPU cores
        if self.hwmon:
            h = self.hwmon
            t = read_int(f"{h}/temp1_input", 0)
            g["temp"] = t / 1000 if t else None
            for i in (2, 3):
                lbl = read(f"{h}/temp{i}_label", "")
                if lbl and "mem" in lbl:
                    tm = read_int(f"{h}/temp{i}_input", 0)
                    g["temp_mem"] = tm / 1000 if tm else None
            if g["pkg_power"] is None:
                # on an APU the amdgpu hwmon power (label PPT) is the whole package
                p = read_int(f"{h}/power1_average", 0) or read_int(f"{h}/power1_input", 0)
                g["pkg_power"] = p / 1e6 if p else None
            if not g["sclk"]:
                f = read_int(f"{h}/freq1_input", 0)
                g["sclk"] = f // 1_000_000 if f else None
            if not g["mclk"]:
                f = read_int(f"{h}/freq2_input", 0)
                g["mclk"] = f // 1_000_000 if f else None
        return {"gpu": g}

    @staticmethod
    def _dpm_current(path):
        txt = read(path)
        if not txt:
            return None
        for line in txt.splitlines():
            if line.rstrip().endswith("*"):
                mm = re.search(r"(\d+)\s*M?hz", line, re.I)
                if mm:
                    return int(mm.group(1))
        return None

    def _cpu(self):
        lines = (read("/proc/stat", "") or "").splitlines()
        cur = {}
        for line in lines:
            if line.startswith("cpu"):
                parts = line.split()
                vals = list(map(int, parts[1:]))
                idle = vals[3] + vals[4]
                cur[parts[0]] = (sum(vals), idle)
        out = {"cpu_total": 0.0, "cpu_cores": []}
        if self._prev_cpu:
            for k, (tot, idle) in cur.items():
                pt, pi = self._prev_cpu.get(k, (tot, idle))
                dt = tot - pt
                pct = 100.0 * (1 - (idle - pi) / dt) if dt > 0 else 0.0
                if k == "cpu":
                    out["cpu_total"] = pct
                else:
                    out["cpu_cores"].append(pct)
        else:
            out["cpu_cores"] = [0.0] * (len(cur) - 1)
        self._prev_cpu = cur
        # load avg
        la = (read("/proc/loadavg", "0 0 0") or "0 0 0").split()
        out["loadavg"] = " ".join(la[:3])
        # cpu freq (avg of online)
        freqs = []
        base = "/sys/devices/system/cpu"
        try:
            for c in os.listdir(base):
                if re.fullmatch(r"cpu\d+", c):
                    f = read_int(f"{base}/{c}/cpufreq/scaling_cur_freq", 0)
                    if f:
                        freqs.append(f)
        except OSError:
            pass
        out["cpu_mhz"] = (sum(freqs) / len(freqs) / 1000) if freqs else None
        return out

    def _npu(self):
        if not self.npu_dev:
            return None
        n = {"present": True, "users": 0, "fw": read(f"{self.npu_dev}/device/fw_version") or read(f"{self.npu_dev}/device/vbnv")}
        # power state (runtime PM) tells us whether the NPU is awake
        n["pm"] = read(f"{self.npu_dev}/device/power/runtime_status", "?")
        return n

    def _procs(self, now):
        """Scan /proc for processes; attach GPU memory & engine busy via fdinfo."""
        procs = []
        ticks = os.sysconf("SC_CLK_TCK")
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/stat") as f:
                    st = f.read()
                name = st[st.index("(") + 1: st.rindex(")")]
                rest = st[st.rindex(")") + 2:].split()
                utime, stime = int(rest[11]), int(rest[12])
                ppid = int(rest[1])
                rss = int(rest[21]) * os.sysconf("SC_PAGE_SIZE")
                cmd = (read(f"/proc/{pid}/cmdline", "") or "").replace("\0", " ").strip()
            except (OSError, ValueError, IndexError):
                continue
            vram = gtt = cpu_mem = req = 0
            gfx_ns = comp_ns = 0
            has_gpu = False
            npu = False
            fdinfo_dir = f"/proc/{pid}/fdinfo"
            unreadable = False
            try:
                fds = os.listdir(f"/proc/{pid}/fd")
            except PermissionError:
                fds, unreadable = [], True
            except OSError:
                fds = []
            seen_clients = set()
            for fd in fds:
                try:
                    target = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if target.startswith("/dev/accel/"):
                    npu = True
                if not target.startswith("/dev/dri/"):
                    continue
                txt = read(f"{fdinfo_dir}/{fd}", "")
                if not txt or "drm-driver:" not in txt:
                    continue
                kv = {}
                for line in txt.splitlines():
                    k, _, v = line.partition(":")
                    kv[k.strip()] = v.strip()
                if kv.get("drm-driver") != "amdgpu":
                    continue
                cid = kv.get("drm-client-id")
                if cid in seen_clients:      # dup'd fd, same client
                    continue
                seen_clients.add(cid)
                has_gpu = True
                vram += self._kib(kv.get("drm-memory-vram") or kv.get("drm-resident-vram") or kv.get("drm-total-vram"))
                gtt += self._kib(kv.get("drm-memory-gtt") or kv.get("drm-resident-gtt") or kv.get("drm-total-gtt"))
                cpu_mem += self._kib(kv.get("drm-memory-cpu") or kv.get("drm-resident-cpu") or kv.get("drm-total-cpu"))
                req += self._kib(kv.get("amd-requested-vram")) + self._kib(kv.get("amd-requested-gtt"))
                gfx_ns += self._ns(kv.get("drm-engine-gfx"))
                comp_ns += self._ns(kv.get("drm-engine-compute"))
            cpu_ticks = utime + stime
            prev = self._prev_fd.get(pid)
            cpu_pct = gfx_pct = comp_pct = 0.0
            if prev:
                pt, pgfx, pcomp, pticks = prev
                dt = now - pt
                if dt > 0:
                    cpu_pct = 100.0 * (cpu_ticks - pticks) / ticks / dt
                    gfx_pct = 100.0 * (gfx_ns - pgfx) / (dt * 1e9)
                    comp_pct = 100.0 * (comp_ns - pcomp) / (dt * 1e9)
            self._prev_fd[pid] = (now, gfx_ns, comp_ns, cpu_ticks)
            is_ai = bool(AI_PROC_RE.search(name)) or bool(AI_PROC_RE.search(cmd[:200])) or has_gpu or npu
            procs.append({
                "pid": int(pid), "ppid": ppid, "name": name, "cmd": cmd, "rss": rss,
                "vram": vram, "gtt": gtt, "cpu_mem": cpu_mem, "req": req, "gpu": has_gpu, "npu": npu,
                "cpu": max(0.0, cpu_pct), "gfx": max(0.0, gfx_pct), "comp": max(0.0, comp_pct),
                "ai": is_ai, "unreadable": unreadable,
            })
        # ollama's GPU memory lives in its llama-server runner children: tag them
        by_pid = {p["pid"]: p for p in procs}
        for p in procs:
            par = by_pid.get(p["ppid"])
            if par and par["name"] == "ollama" and p["name"] != "ollama":
                p["name"] = "ollama/" + p["name"]
                p["ai"] = True
        # forget dead pids
        alive = {p["pid"] for p in procs}
        for k in list(self._prev_fd):
            if int(k) not in alive:
                del self._prev_fd[k]
        return procs

    @staticmethod
    def _kib(v):
        if not v:
            return 0
        m = re.match(r"(\d+)\s*(\w+)?", v)
        if not m:
            return 0
        n = int(m.group(1))
        unit = (m.group(2) or "").lower()
        return n * {"kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3, "b": 1, "": 1}.get(unit, 1)

    @staticmethod
    def _ns(v):
        if not v:
            return 0
        m = re.match(r"(\d+)", v)
        return int(m.group(1)) if m else 0


class DemoSampler(Sampler):
    """Synthetic Strix Halo data so the UI can be exercised on any machine."""

    VRAM_TOTAL = 4 * GIB
    TOTAL = 184.6 * GIB                           # MemTotal (carve-out excluded)

    def __init__(self, poll_llm=False):
        super().__init__(poll_llm=False)
        self.gpu_name = "Radeon 8065S [DEMO]"
        self.cpu_name = "AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S [DEMO]"
        self.t0 = time.time()
        self.npu_dev = "demo"
        self._walk = 0.0

    def _demo_mem(self, now):
        ph = (now - self.t0) / 12.0
        self._walk = 0.9 * self._walk + random.gauss(0, 1)
        model = 78 * GIB + 20 * GIB * (0.5 + 0.5 * math.sin(ph))
        kv = 6 * GIB * (0.5 + 0.5 * math.sin(ph * 2.3))
        gtt_used = model + kv + 24 * GIB
        cpu_side = 9 * GIB + 0.4 * GIB * math.sin(ph * 7) + 30 * MIB * self._walk
        used = gtt_used + cpu_side
        m = {
            "mem_total": self.TOTAL, "mem_avail": self.TOTAL - used, "mem_used": used,
            "mem_cache": 45 * GIB + 3 * GIB * math.sin(ph * 5) + 60 * MIB * self._walk,
            "mem_free": 7.2 * GIB,
            "swap_total": 8 * GIB, "swap_used": 300 * MIB, "hugepages": 0,
            "vram_used": 3.6 * GIB + 0.2 * GIB * math.sin(ph * 4), "gtt_used": gtt_used,
        }
        return m, ph, model, kv

    def sample_mem(self):
        return self._demo_mem(time.time())[0]

    def sample(self):
        now = time.time()
        m, ph, model, kv = self._demo_mem(now)
        vram_used = m.pop("vram_used")
        gtt_used = m.pop("gtt_used")
        busy = max(0, min(100, 60 + 38 * math.sin(ph * 3.1)))
        cores = [max(0, min(100, 20 + 30 * math.sin(ph * 2 + i))) for i in range(32)]
        s = {
            "t": now,
            "gpu": {
                "vram_total": self.VRAM_TOTAL, "vram_used": vram_used,
                "gtt_total": self.TOTAL - self.VRAM_TOTAL, "gtt_used": gtt_used,
                "vis_vram_used": vram_used, "busy": int(busy),
                "sclk": int(600 + 2400 * busy / 100), "mclk": 1066, "fclk": 2000,
                "temp": 58 + busy * 0.12, "temp_mem": None,
                "power": 12 + busy * 0.55, "pkg_power": 30 + busy * 0.9, "cpu_power": 10 + busy * 0.2,
                "link": "16.0 GT/s PCIe x16",
            },
            "cpu_total": sum(cores) / len(cores), "cpu_cores": cores,
            "loadavg": "3.2 2.9 2.4", "cpu_mhz": 3400,
            "npu": {"present": True, "users": 1, "fw": "1.1.2.65", "pm": "active" if busy > 40 else "suspended"},
            "procs": [
                {"pid": 4242, "ppid": 6096, "name": "ollama/llama-server", "cmd": "/usr/local/bin/ollama runner --model qwen4-35b-a3b --ctx-size 65536", "rss": 1.2 * GIB,
                 "vram": vram_used, "gtt": model + kv, "cpu_mem": 0, "req": model + kv + vram_used, "gpu": True, "npu": False,
                 "cpu": 180 + 90 * math.sin(ph), "gfx": 0, "comp": busy * 0.98, "ai": True},
                {"pid": 5151, "ppid": 1, "name": "llama-server", "cmd": "llama-server -m gemma-3-27b.gguf -ngl 99 --port 9931 --metrics", "rss": 0.9 * GIB,
                 "vram": 0.18 * GIB, "gtt": 24 * GIB, "cpu_mem": 0, "req": 24.2 * GIB, "gpu": True, "npu": False,
                 "cpu": 12, "gfx": 0, "comp": 2, "ai": True},
                {"pid": 6161, "ppid": 1, "name": "python3", "cmd": "python3 whisper_live.py --npu", "rss": 2.1 * GIB,
                 "vram": 0, "gtt": 0, "cpu_mem": 0, "req": 0, "gpu": False, "npu": True,
                 "cpu": 35, "gfx": 0, "comp": 0, "ai": True},
                {"pid": 777, "ppid": 1, "name": "gnome-shell", "cmd": "gnome-shell", "rss": 0.6 * GIB,
                 "vram": 0.3 * GIB, "gtt": 0.1 * GIB, "cpu_mem": 0, "req": 0.4 * GIB, "gpu": True, "npu": False,
                 "cpu": 4, "gfx": 3, "comp": 0, "ai": False},
            ],
            "llm": {"ollama": {"models": [{"name": "qwen4:35b-a3b-q4_K_M", "size": model + kv, "size_vram": model + kv, "digest": "ab" * 32,
                                            "expires_at": "2026-12-11T23:00:00Z",
                                            "details": {"quantization_level": "Q4_K_M", "parameter_size": "56.4B"}}]},
                    "ollama_runners": [{"port": 44431, "pid": 4242, "digest": "ab" * 32, "slots": [],
                                        "tok": {"pp": None, "gen": 52 + 6 * math.sin(ph * 4), "ttft": None,
                                                "ttft_approx": False, "queue": None, "live": True, "metrics": False}}],
                    "llama": [{"port": 9931, "pid": 5151, "model": "gemma-3-27b-it-Q4_K_M.gguf",
                               "slots": [{"id": 0, "is_processing": busy > 50, "n_ctx": 32768, "n_past": int(8000 + 7000 * math.sin(ph))}],
                               "tok": {"pp": 780 + 60 * math.sin(ph * 2), "gen": 36 + 4 * math.sin(ph * 5),
                                       "ttft": 1.2 + 0.4 * math.sin(ph), "ttft_approx": False,
                                       "queue": 2 if busy > 85 else 0, "live": busy > 50, "metrics": True}}],
                    "t": now},
        }
        s.update(m)
        return s


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

BLOCKS_V = " ▁▂▃▄▅▆▇█"
BLOCKS_H = " ▏▎▍▌▋▊▉█"

C_DEFAULT, C_TITLE, C_VRAM, C_GTT, C_SYS, C_GOOD, C_WARN, C_BAD, C_DIM, C_HDR, C_NPU = range(11)

FG = {}            # colour pair -> its foreground colour number
SEG = {}           # memory segment -> colour number
RICH = False       # 256-colour terminal
_pairs = {}

FRAME = 0.1                                   # animation frame, seconds


_layout_cache = {}


def cpu_layout(n):
    """Logical CPUs grouped as [CCD][physical core][thread] from sysfs.

    Falls back to one group of single-thread cores when topology is missing.
    """
    if n in _layout_cache:
        return _layout_cache[n]

    def cpus(txt):
        out = []
        for part in (txt or "").split(","):
            a, _, b = part.partition("-")
            if a.isdigit():
                out += range(int(a), int(b or a) + 1)
        return out
    base = "/sys/devices/system/cpu"
    cores, l3 = {}, {}
    for i in range(n):
        sib = cpus(read(f"{base}/cpu{i}/topology/thread_siblings_list")) or [i]
        cores[min(sib)] = sorted(sib)
        grp = cpus(read(f"{base}/cpu{i}/cache/index3/shared_cpu_list")) or [0]
        l3[min(sib)] = min(grp)
    groups = {}
    for c in sorted(cores):
        groups.setdefault(l3[c], []).append(cores[c])
    out = [groups[k] for k in sorted(groups)] or [[[i] for i in range(n)]]
    _layout_cache[n] = out
    return out


def init_colors():
    global RICH
    curses.start_color()
    curses.use_default_colors()
    RICH = curses.COLORS >= 256
    pairs = {
        C_TITLE: (curses.COLOR_CYAN, -1),
        C_VRAM: (curses.COLOR_MAGENTA, -1),
        C_GTT: (curses.COLOR_BLUE, -1),
        C_SYS: (curses.COLOR_YELLOW, -1),
        C_GOOD: (curses.COLOR_GREEN, -1),
        C_WARN: (curses.COLOR_YELLOW, -1),
        C_BAD: (curses.COLOR_RED, -1),
        C_DIM: (curses.COLOR_WHITE, -1),
        C_HDR: (curses.COLOR_BLACK, curses.COLOR_CYAN),
        C_NPU: (curses.COLOR_GREEN, -1),
    }
    for k, (fg, bg) in pairs.items():
        FG[k] = fg
        try:
            curses.init_pair(k, fg, bg)
        except curses.error:
            pass
    SEG.update(vram=curses.COLOR_MAGENTA, gtt=curses.COLOR_BLUE, cpu=curses.COLOR_YELLOW,
               cache=245 if RICH else curses.COLOR_WHITE,
               free=238 if RICH else curses.COLOR_BLACK,
               avail=curses.COLOR_GREEN)


def cpair(fg, bg=-1):
    """Attribute for an arbitrary foreground/background, allocated on demand."""
    key = (fg, bg)
    if key not in _pairs:
        n = 20 + len(_pairs)
        try:
            curses.init_pair(n, fg, bg)
        except (curses.error, ValueError):
            n = 0
        _pairs[key] = n
    return curses.color_pair(_pairs[key])


def col(k, bold=False, dim=False):
    a = curses.color_pair(k)
    if bold:
        a |= curses.A_BOLD
    if dim:
        a |= curses.A_DIM
    return a


def put(win, y, x, text, attr=0):
    """addstr that never raises and clips to the window."""
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    if x < 0:
        text = text[-x:]
        x = 0
    text = text[: w - x]
    if not text:
        return
    try:
        win.addstr(y, x, text, attr)
    except curses.error:
        pass


def pct_color(p, warn=70, bad=90):
    return C_BAD if p >= bad else C_WARN if p >= warn else C_GOOD


def hbar(frac, width, color=None, label=""):
    """Return list of (text, attr) segments for a horizontal bar."""
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    rem = frac * width - full
    partial = BLOCKS_H[int(rem * 8)] if full < width else ""
    bar = "█" * full + partial
    bar = bar.ljust(width)
    if label:
        # overlay label right-aligned
        lab = label[:width]
        bar = bar[: width - len(lab)] + lab
    c = color if color is not None else pct_color(frac * 100)
    return bar, c


def box(win, y, x, h, w, title="", attr=0):
    if h < 2 or w < 2:
        return
    put(win, y, x, "┌" + "─" * (w - 2) + "┐", attr)
    for i in range(1, h - 1):
        put(win, y + i, x, "│", attr)
        put(win, y + i, x + w - 1, "│", attr)
    put(win, y + h - 1, x, "└" + "─" * (w - 2) + "┘", attr)
    if title:
        put(win, y, x + 2, f" {title} ", col(C_TITLE, bold=True))


def fmt_rate(v):
    if v is None:
        return "-"
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


class UI:
    def __init__(self, stdscr, sampler, interval, hist_len=600):
        self.scr = stdscr
        self.sampler = sampler
        self.interval = interval
        self.show_all = False
        self.show_help = False
        self.hist_gpu_mem = deque(maxlen=hist_len)   # fraction of total unified memory held by GPU
        self.hist_sys_mem = deque(maxlen=hist_len)   # fraction used overall
        self.hist_busy = deque(maxlen=hist_len)
        self.hist_cpu = deque(maxlen=hist_len)
        self.hist_pkg = deque(maxlen=hist_len)       # package power, W
        self.hist_gpu_w = deque(maxlen=hist_len)     # GPU power, W
        self.peak_gpu = 0
        # animation state for the memory gauge
        self.disp = None                             # eased segment sizes
        self._anim_t = None

    # -- main loop ---------------------------------------------------------
    def run(self):
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        self.scr.keypad(True)
        self.scr.timeout(int(FRAME * 1000))
        curses.mousemask(curses.BUTTON1_CLICKED | curses.BUTTON1_PRESSED | curses.BUTTON1_RELEASED)
        curses.mouseinterval(0)
        self._footer_hits = []      # (x0, x1, key) regions drawn by draw_footer
        init_colors()
        last = 0
        s = None
        while True:
            now = time.time()
            if s is None or now - last >= self.interval:
                s = self.sampler.sample()
                self._record(s)
                last = now
            else:
                self._merge_mem(s, self.sampler.sample_mem())
            self._animate(s, now)
            self.draw(s)
            try:
                ch = self.scr.getch()
            except KeyboardInterrupt:
                return
            if ch == curses.KEY_MOUSE:
                ch = self._mouse_key()
            if ch in (ord("q"), ord("Q"), 27, curses.KEY_F10):
                return
            elif ch in (ord("+"), ord("="), curses.KEY_F8):
                self.interval = min(10.0, self.interval * 1.5)
            elif ch in (ord("-"), ord("_"), curses.KEY_F7):
                self.interval = max(0.1, self.interval / 1.5)
            elif ch in (ord("a"), ord("A"), curses.KEY_F2):
                self.show_all = not self.show_all
            elif ch in (ord("o"), ord("O"), curses.KEY_F3):
                self.sampler.poll_llm = not self.sampler.poll_llm
            elif ch in (ord("?"), curses.KEY_F1):
                self.show_help = not self.show_help

    def _mouse_key(self):
        """Map a click on the footer bar to its function key, htop-style."""
        try:
            _, mx, my, _, bstate = curses.getmouse()
        except curses.error:
            return -1
        if not bstate & (curses.BUTTON1_CLICKED | curses.BUTTON1_PRESSED):
            return -1
        if my != self.scr.getmaxyx()[0] - 1:
            return -1
        for x0, x1, key in self._footer_hits:
            if x0 <= mx < x1:
                return key
        return -1

    @staticmethod
    def unified_total(s):
        g = s["gpu"]
        return (s["mem_total"] + (g["vram_total"] if g else 0)) or 1

    @staticmethod
    def _merge_mem(s, m):
        for k, v in m.items():
            if k in ("vram_used", "gtt_used"):
                if s["gpu"]:
                    s["gpu"][k] = v
            else:
                s[k] = v

    def mem_segs(self, s):
        """Unified memory split into the stacked segments, in bytes."""
        total = self.unified_total(s)
        g = s["gpu"] or {"vram_used": 0, "gtt_used": 0}
        vram, gtt = g["vram_used"], g["gtt_used"]
        # GTT is counted inside MemTotal/used; the VRAM carve-out is outside it
        cpu = max(0, s["mem_used"] - gtt)
        avail = max(0, s["mem_avail"])
        cache = min(s["mem_cache"], avail)          # reclaimable, part of avail
        free = max(0, total - vram - gtt - cpu - cache)
        return {"vram": vram, "gtt": gtt, "cpu": cpu, "cache": cache, "free": free, "avail": avail}

    def _animate(self, s, now):
        """Ease the gauge towards the live values."""
        seg = self.mem_segs(s)
        dt = now - self._anim_t if self._anim_t else 0
        self._anim_t = now
        if self.disp is None or dt <= 0 or dt > 3:
            self.disp = dict(seg)
            return
        a = min(1.0, dt * 8)
        for k, v in seg.items():
            self.disp[k] += (v - self.disp[k]) * a

    def _record(self, s):
        total = self.unified_total(s)
        g = s["gpu"]
        gpu_mem = (g["vram_used"] + g["gtt_used"]) if g else 0
        self.peak_gpu = max(self.peak_gpu, gpu_mem)
        self.hist_gpu_mem.append(gpu_mem / total)
        self.hist_sys_mem.append((s["mem_used"] + (g["vram_used"] if g else 0)) / total)
        self.hist_busy.append(max(0, g["busy"]) / 100 if g and g["busy"] >= 0 else 0)
        self.hist_cpu.append(s["cpu_total"] / 100)
        self.hist_pkg.append((g and g.get("pkg_power")) or 0)
        self.hist_gpu_w.append((g and g.get("power")) or 0)

    # -- drawing -----------------------------------------------------------
    def draw(self, s):
        scr = self.scr
        scr.erase()
        H, W = scr.getmaxyx()
        if H < 20 or W < 80:
            put(scr, 0, 0, f"umtop needs at least 80x20 (have {W}x{H})", col(C_BAD))
            scr.refresh()
            return
        self.draw_header(s, W)
        top_h = max(12, min(22, (H - 2) // 2 + 2))
        # layout: [gauge] [history ...] [stats]
        gauge_w = 36
        stats_w = 46
        hist_w = W - gauge_w - stats_w
        if hist_w < 24:
            stats_w = max(26, W - gauge_w - 24)
            hist_w = W - gauge_w - stats_w
        y0 = 1
        self.draw_gauge(s, y0, 0, top_h, gauge_w)
        self.draw_history(s, y0, gauge_w, top_h, hist_w)
        self.draw_stats(s, y0, gauge_w + hist_w, top_h, stats_w)
        rest = H - top_h - 2
        rows = self.llm_rows(s)[: max(0, rest - 4 - 3)]
        llm_h = len(rows) + 3 if rows else 0
        if llm_h:
            self.draw_llm(rows, y0 + top_h, 0, llm_h, W)
        self.draw_procs(s, y0 + top_h + llm_h, 0, rest - llm_h, W)
        self.draw_footer(s, H - 1, W)
        if self.show_help:
            self.draw_help(H, W)
        scr.refresh()

    def draw_header(self, s, W):
        name = self.sampler.cpu_name
        name = re.sub(r"\s+w/.*", "", name)
        g = s["gpu"]
        mem = (f"{gib(self.unified_total(s)):.0f} GiB unified ({gib(g['vram_total']):.0f}G VRAM + {gib(s['mem_total']):.0f}G RAM)"
               if g else f"{gib(s['mem_total']):.0f} GiB RAM")
        left = f" umtop   {name}  ·  {self.sampler.gpu_name}  ·  {mem}"
        right = time.strftime("%H:%M:%S") + f"  {self.interval:.1f}s "
        line = left.ljust(W - len(right)) + right
        put(self.scr, 0, 0, line[:W], col(C_HDR, bold=True))
        # the name itself in the bar's inverse colours, htop-style
        put(self.scr, 0, 0, " umtop "[:W], cpair(curses.COLOR_CYAN, curses.COLOR_BLACK) | curses.A_BOLD)

    def draw_gauge(self, s, y, x, h, w):
        """Stacked unified-memory bar and legend."""
        box(self.scr, y, x, h, w, "UNIFIED MEMORY")
        total = self.unified_total(s)
        seg = self.mem_segs(s)
        disp = self.disp or seg
        inner_h = h - 4
        bar_w = 8
        bx = x + 2
        by = y + 2
        used_pct = 100.0 * (seg["vram"] + seg["gtt"] + seg["cpu"]) / total
        gpu_pct = 100.0 * (seg["vram"] + seg["gtt"]) / total
        put(self.scr, y + 1, bx, f"{gpu_pct:5.1f}% GPU", col(C_VRAM, bold=True))
        # stacked from the bottom in eighths of a cell: each cell shows the
        # lower segment as foreground and the one above it as background
        order = ("vram", "gtt", "cpu", "cache", "free")
        units = alloc_units([disp[k] for k in order], inner_h * 8, keep=(0, 1, 2, 3))
        cells = []
        for k, u in zip(order, units):
            cells += [SEG[k]] * u
        # only real usage (VRAM, GTT, CPU) is drawn solid, so the bar rises and
        # falls with it; reclaimable cache is a light shade and free is empty
        soft = (SEG["cache"], SEG["free"])
        for r in range(inner_h):
            sub = cells[r * 8:(r + 1) * 8]
            kinds = []
            for c in sub:
                if c not in kinds:
                    kinds.append(c)
            if len(kinds) > 2:          # more than two in one cell: keep the two largest
                kinds = sorted(sorted(kinds, key=sub.count, reverse=True)[:2], key=sub.index)
            lower = kinds[0]
            if lower == SEG["free"]:
                # faint dotted track so the empty part still reads as the bar
                glyph, attr = ("·" if r % 2 == 0 else " ").center(bar_w), col(C_DIM, dim=True)
            elif lower == SEG["cache"]:
                glyph, attr = "░", cpair(SEG["cache"])
            elif len(kinds) == 1:
                glyph, attr = "█", cpair(lower)
            else:
                upper = kinds[1]
                bg = -1 if upper in soft else upper
                glyph, attr = BLOCKS_V[sub.index(upper)], cpair(lower, bg)
            put(self.scr, by + inner_h - 1 - r, bx, glyph if len(glyph) == bar_w else glyph * bar_w, attr)
        # scale ticks on right of bar
        tx = bx + bar_w
        for frac, lab in ((1.0, f"{gib(total):.0f}G"), (0.75, "75%"), (0.5, "50%"), (0.25, "25%"), (0.0, "0")):
            ry = by + inner_h - 1 - int(round(frac * (inner_h - 1)))
            put(self.scr, ry, tx, f"┤{lab}", col(C_DIM, dim=True))
        put(self.scr, y + h - 2, bx, f"used {used_pct:4.0f}%", col(pct_color(used_pct, 80, 95), bold=True))
        # legend; cache is the reclaimable part of avail
        rx = tx + 7
        legend = (("vram", "VRAM"), ("gtt", "GTT"), ("cpu", "CPU"), ("avail", "avail"), ("cache", "cache"))
        for i, (k, lab) in enumerate(legend):
            ly = y + 1 + i
            if ly >= y + h - 1:
                break
            if k == "avail":
                put(self.scr, ly, rx, "░", cpair(SEG["cache"]))
            else:
                put(self.scr, ly, rx, "█", cpair(SEG[k]))
            put(self.scr, ly, rx + 2, f"{lab:<5}{fmt_mem(seg[k]):>8}", curses.A_BOLD)
        # memory per loaded model, filling the space under the legend
        my = y + 7
        lw = x + w - 1 - rx
        models = [r for r in self.llm_rows(s) if r.get("gpu") or r.get("rss")]
        if models and my < y + h - 2 and lw >= 12:
            put(self.scr, my, rx, "GPU mem by model"[:lw], col(C_DIM, dim=True))
            for i, r in enumerate(models):
                ly = my + 1 + i
                if ly >= y + h - 2:
                    break
                name = re.sub(r"\.gguf$", "", r["model"]).split(":")[0] if r["model"] != "?" else r["server"]
                mem = fmt_mem(r["gpu"] or 0, 1) if r.get("gpu") else "?"
                put(self.scr, ly, rx, f"{name[:lw - 7]:<{lw - 7}}{mem:>7}", col(C_VRAM, bold=True))

    def draw_history(self, s, y, x, h, w):
        box(self.scr, y, x, h, w, "HISTORY")
        iw = w - 2
        ih = h - 2
        if ih < 9 or iw < 10:
            return
        # three stacked graphs, each under its own label row:
        # memory (GPU share inside total used), GPU busy + CPU, power in watts
        body = ih - 3
        pow_h = max(2, body // 4)
        act_h = max(2, body // 4)
        mem_h = body - pow_h - act_h
        g = s["gpu"]
        row = y + 1
        gpu_now = (g["vram_used"] + g["gtt_used"]) if g else 0
        segs = [(f"GPU memory {fmt_mem(gpu_now)}", col(C_VRAM, bold=True)),
                (f"   peak {fmt_mem(max(self.peak_gpu, gpu_now))}", col(C_DIM)),
                (f"   total used {fmt_mem(s['mem_used'] + (g['vram_used'] if g else 0))}", col(C_SYS, bold=True))]
        self._segments(row, x + 2, iw - 2, segs)
        self._graph(row + 1, x + 1, mem_h, iw, self.hist_sys_mem, C_SYS, under=self.hist_gpu_mem, under_c=C_VRAM)
        row += 1 + mem_h
        busy_now = g["busy"] if g else -1
        segs = [(f"GPU {busy_now:3d}%" if busy_now >= 0 else "GPU  n/a", col(C_GOOD, bold=True)),
                (f"   CPU {s['cpu_total']:3.0f}%", col(C_WARN, bold=True))]
        self._segments(row, x + 2, iw - 2, segs)
        self._graph(row + 1, x + 1, act_h, iw, self.hist_busy, C_GOOD, under=self.hist_cpu, under_c=C_WARN, overlay=True)
        row += 1 + act_h
        pkg = list(self.hist_pkg)[-iw:]
        gpw = list(self.hist_gpu_w)[-iw:]
        if not any(pkg) and not any(gpw):
            self._segments(row, x + 2, iw - 2, [("power  n/a", col(C_DIM))])
            return
        top = nice_ceil(max(pkg + gpw))
        segs = [("power", col(C_DIM))]
        if pkg[-1]:
            segs.append((f" pkg {pkg[-1]:.0f}W", col(C_TITLE, bold=True)))
        if gpw[-1]:
            segs.append((f"   GPU {gpw[-1]:.0f}W", col(C_VRAM, bold=True)))
        segs.append((f"   scale 0-{top}W", col(C_DIM, dim=True)))
        self._segments(row, x + 2, iw - 2, segs)
        self._graph(row + 1, x + 1, pow_h, iw, [p / top for p in pkg], C_TITLE,
                    under=[p / top for p in gpw] if any(gpw) else None, under_c=C_VRAM)

    def _segments(self, y, x, maxw, segs):
        """Draw coloured text segments on one line, clipped to maxw columns."""
        for text, attr in segs:
            if maxw <= 0:
                break
            put(self.scr, y, x, text[:maxw], attr)
            x += len(text)
            maxw -= len(text)

    def _graph(self, y, x, h, w, series, color, under=None, under_c=None, overlay=False):
        """Right-aligned block graph in eighths of a cell.

        `under` is a second series. Stacked (default): it is a share of the
        main series and fills the bottom of it. Overlay: the two are
        independent and drawn over each other.
        """
        if h <= 0:
            return
        n = min(w, len(series))
        data = list(series)[-n:]
        udata = list(under)[-n:] if under else None

        def eighths(val, r):
            f = val * h - r
            return 8 if f >= 1 else (max(1, int(f * 8)) if f > 0 else 0)

        for i in range(n):
            cx = x + w - n + i
            v = max(0.0, min(1.0, data[i]))
            u = max(0.0, min(1.0, udata[i])) if udata else 0.0
            for r in range(h):
                kv = eighths(v, r)
                ku = eighths(u, r) if udata else 0
                if not kv and not ku:
                    continue
                if not ku:
                    ch, attr = BLOCKS_V[kv], col(color)
                elif not kv:
                    ch, attr = BLOCKS_V[ku], col(under_c)
                elif overlay and kv == 8 and ku == 8:
                    ch, attr = "▓", col(color)
                elif kv == 8 and ku < 8:
                    ch, attr = BLOCKS_V[ku], cpair(FG[under_c], FG[color])
                elif overlay and ku == 8:
                    ch, attr = BLOCKS_V[kv], cpair(FG[color], FG[under_c])
                elif ku >= kv:
                    ch, attr = BLOCKS_V[ku], col(under_c)
                else:
                    ch, attr = BLOCKS_V[kv], col(color)
                put(self.scr, y + h - 1 - r, cx, ch, attr)

    def draw_stats(self, s, y, x, h, w):
        box(self.scr, y, x, h, w, "GPU · NPU · CPU")
        g = s["gpu"]
        r = y + 1
        iw = w - 4
        cx = x + 2

        def line(label, value, c=C_DEFAULT, bold=False):
            nonlocal r
            if r >= y + h - 1:
                return
            put(self.scr, r, cx, f"{label:<10}", col(C_DIM))
            put(self.scr, r, cx + 10, str(value)[: iw - 10], col(c, bold=bold))
            r += 1

        def bar_line(label, frac, text, c=None):
            nonlocal r
            if r >= y + h - 1:
                return
            put(self.scr, r, cx, f"{label:<10}", col(C_DIM))
            bw = iw - 10 - len(text) - 1
            if bw > 3:
                bar, cc = hbar(frac, bw, c)
                put(self.scr, r, cx + 10, bar, col(cc))
            put(self.scr, r, cx + iw - len(text), text, col(c if c is not None else pct_color(frac * 100), bold=True))
            r += 1

        if g:
            bar_line("GPU", max(0, g["busy"]) / 100, f"{g['busy']:3d}%" if g["busy"] >= 0 else " n/a")
            vt = g["vram_total"] or 1
            bar_line("VRAM", g["vram_used"] / vt, f"{fmt_mem(g['vram_used'])}/{fmt_mem(vt, 0)}", C_VRAM)
            gt = g["gtt_total"] or 1
            bar_line("GTT", g["gtt_used"] / gt, f"{fmt_mem(g['gtt_used'])}/{fmt_mem(gt, 0)}", C_GTT)
            clk = []
            if g["sclk"]:
                clk.append(f"gfx {g['sclk']}")
            if g["mclk"]:
                clk.append(f"mem {g['mclk']}")
            if g["fclk"]:
                clk.append(f"fclk {g['fclk']}")
            line("clocks", (" ".join(clk) + " MHz") if clk else "n/a")
            tt = []
            if g["temp"] is not None:
                tt.append(f"{g['temp']:.0f}°C")
            if g["temp_mem"] is not None:
                tt.append(f"mem {g['temp_mem']:.0f}°C")
            tc = pct_color(g["temp"] or 0, 80, 95)
            line("GPU temp", " ".join(tt) if tt else "n/a", tc)
            pw = []
            if g.get("pkg_power") is not None:
                pw.append(f"pkg {g['pkg_power']:.0f}W")
            if g.get("power") is not None:
                pw.append(f"GPU {g['power']:.0f}W")
            if g.get("cpu_power") is not None:
                pw.append(f"CPU {g['cpu_power']:.0f}W")
            line("power", " · ".join(pw) if pw else "n/a")
        else:
            line("GPU", "no amdgpu device", C_BAD, True)
            r += 5
        n = s["npu"]
        if n:
            st = n.get("pm", "?")
            c = C_NPU if st == "active" else C_DIM
            users = sum(1 for p in s["procs"] if p["npu"])
            line("NPU XDNA", f"{st} · {users} proc{'s' if users != 1 else ''} using it", c, bold=(st == "active"))
        else:
            line("NPU XDNA", "not detected (amdxdna)", C_DIM)
        r += 1 if r < y + h - 1 else 0
        bar_line("CPU", s["cpu_total"] / 100, f"{s['cpu_total']:3.0f}%")
        line("load", f"{s['loadavg']}" + (f"   {s['cpu_mhz']:.0f} MHz" if s.get("cpu_mhz") else ""))
        if s["swap_total"]:
            sw = s["swap_used"] / s["swap_total"]
            bar_line("swap", sw, f"{fmt_mem(s['swap_used'])}/{fmt_mem(s['swap_total'], 0)}", pct_color(sw * 100, 10, 50))
        # per-core matrix: one column per physical core (grouped by CCD),
        # one row per hardware thread of that core
        cores = s["cpu_cores"]
        if not cores or r >= y + h - 2:
            return
        r += 1                                  # blank line above the grid
        groups = cpu_layout(len(cores))
        nthr = max(len(c) for g in groups for c in g)
        bottom = y + h - 1
        lab_w = 10
        put(self.scr, r, cx, "CPU cores", col(C_DIM))
        hdr_r, r = r, r + 1
        gx = cx + lab_w
        col_x = []                            # x of each physical core column
        for gi, g in enumerate(groups):
            if len(groups) > 1 and hdr_r and gx + 2 * len(g) <= cx + iw + 2:
                put(self.scr, hdr_r, gx, f"CCD{gi}"[: 2 * len(g)], col(C_DIM, dim=True))
            for _ in g:
                col_x.append(gx)
                gx += 2
            gx += 1
        flat = [c for g in groups for c in g]
        for t in range(nthr):
            if r >= bottom:
                break
            put(self.scr, r, cx, f"thr {t + 1}" if nthr > 1 else "load", col(C_DIM))
            for ci, core in enumerate(flat):
                if t >= len(core) or core[t] >= len(cores):
                    continue
                v = cores[core[t]]
                lvl = min(8, int(v / 100 * 8 + 0.5))
                if lvl == 0:
                    put(self.scr, r, col_x[ci], "▁", col(C_DIM, dim=True))
                else:
                    put(self.scr, r, col_x[ci], BLOCKS_V[lvl], col(pct_color(v), bold=True))
            r += 1
        if r < bottom:                         # core-number axis
            put(self.scr, r, cx, "core", col(C_DIM, dim=True))
            for ci in range(0, len(flat), 4):
                put(self.scr, r, col_x[ci], str(ci), col(C_DIM, dim=True))
            r += 1

    def llm_rows(self, s):
        """One table row per loaded ollama model / llama-server instance."""
        rows = []
        llm = s.get("llm") or {}
        o = llm.get("ollama")
        models = (o.get("models") or []) if isinstance(o, dict) else []
        runners = llm.get("ollama_runners") or []
        by_pid = {p["pid"]: p for p in s.get("procs") or []}

        def mem_of(pid):
            p = by_pid.get(pid)
            if not p:
                return None, None
            gpu = None if p.get("unreadable") else p["vram"] + p["gtt"]
            return gpu, p["rss"]
        by_digest = {r["digest"]: r for r in runners if r.get("digest")}
        for m in models[:3]:
            name = m.get("name", "?")
            q = (m.get("details") or {}).get("quantization_level", "")
            if q and q.lower() not in name.lower():
                name += " " + q
            on_gpu = m.get("size_vram", 0) / (m.get("size", 1) or 1) * 100
            dg = (m.get("digest") or "").split(":")[-1]
            run = by_digest.get(dg)
            if run is None and len(models) == 1 and len(runners) == 1:
                run = runners[0]                  # older ollama: no digest to match on
            tok = run["tok"] if run else None
            sl = run["slots"] if run else []
            note = f"{fmt_mem(m.get('size', 0))} {on_gpu:.0f}% on GPU"
            if not tok:
                note += " · no token stats from ollama"
            gpu, rss = mem_of(run["pid"]) if run else (None, None)
            if gpu is None:
                gpu = m.get("size_vram")          # ollama's own figure from /api/ps
            busy = sum(1 for x in sl if x.get("is_processing"))
            past = max((self._ctx_used(x) for x in sl), default=0)
            rows.append({"server": f"ollama :{run['port']}" if run else "ollama", "model": name, "tok": tok,
                         "slots": f"{busy}/{len(sl)}" if sl else "-",
                         "ctx": f"{past}/{sl[0].get('n_ctx', 0)}" if sl else "-",
                         "note": note, "gpu": gpu, "rss": rss, "active": bool(tok and tok["live"])})
        for srv in (llm.get("llama") or [])[:4]:
            sl = srv.get("slots") or []
            tok = srv.get("tok")
            busy = sum(1 for x in sl if x.get("is_processing"))
            past = max((self._ctx_used(x) for x in sl), default=0)
            note = "" if (tok and tok["metrics"]) else "start llama-server with --metrics for prompt rate, TTFT, queue"
            gpu, rss = mem_of(srv.get("pid"))
            if gpu is None and rss is not None:
                note = ("run with sudo for GPU memory · " + note).rstrip(" ·")
            rows.append({"server": f"llama.cpp :{srv['port']}", "model": srv.get("model") or "?", "tok": tok,
                         "slots": f"{busy}/{len(sl)}" if sl else "-",
                         "ctx": f"{past}/{sl[0].get('n_ctx', 0)}" if sl else "-",
                         "note": note, "gpu": gpu, "rss": rss, "active": busy > 0})
        return rows

    @staticmethod
    def _ctx_used(slot):
        """Tokens in a slot's context: old builds report n_past, newer ones
        only the prompt length plus the tokens decoded so far."""
        if slot.get("n_past"):
            return slot["n_past"]
        return (slot.get("n_prompt_tokens") or 0) + (Sampler._n_decoded(slot) or 0)

    def draw_llm(self, rows, y, x, h, w):
        box(self.scr, y, x, h, w, "LLM SERVERS")
        mw = max(10, min(30, w - 2 - 96))
        hdr = (f"{'SERVER':<16} {'MODEL':<{mw}} {'PROMPT t/s':>10} {'GEN t/s':>8}  {'TTFT':>7} "
               f"{'QUEUE':>5} {'SLOTS':>5} {'CTX':>12} {'GPU MEM':>8} {'RSS':>8}  NOTE")
        put(self.scr, y + 1, x + 1, hdr[: w - 2].ljust(w - 2), col(C_HDR))
        for i, row in enumerate(rows[: h - 3]):
            t = row["tok"] or {}
            ttft = t.get("ttft")
            ttft_s = "-" if ttft is None else f"{'~' if t.get('ttft_approx') else ''}{ttft:.2f}s"
            q = t.get("queue")
            gm = "?" if row.get("gpu") is None else fmt_mem(row["gpu"], 2)
            rs = "?" if row.get("rss") is None else fmt_mem(row["rss"], 2)
            text = (f"{row['server'][:16]:<16} {row['model'][:mw]:<{mw}} {fmt_rate(t.get('pp')):>10} "
                    f"{fmt_rate(t.get('gen')):>8}{'●' if t.get('live') else ' '} {ttft_s:>7} "
                    f"{'-' if q is None else q:>5} {row['slots']:>5} {row['ctx']:>12} {gm:>8} {rs:>8}  {row['note']}")
            attr = col(C_GOOD, bold=True) if row["active"] else col(C_DEFAULT)
            put(self.scr, y + 2 + i, x + 1, text[: w - 2], attr)

    def draw_procs(self, s, y, x, h, w):
        title = "AI PROCESSES" if not self.show_all else "ALL PROCESSES"
        box(self.scr, y, x, h, w, title)
        procs = s["procs"]
        if not self.show_all:
            procs = [p for p in procs if p["ai"]]
        procs = sorted(procs, key=lambda p: (p["vram"] + p["gtt"], p["rss"], p["cpu"]), reverse=True)
        hdr = f"{'PID':>7} {'NAME':<20} {'GPU MEM':>9} {'VRAM':>8} {'GTT':>8} {'ASKED':>8} {'RSS':>8} {'GPU%':>5} {'CPU%':>6} {'NPU':>3}  COMMAND"
        put(self.scr, y + 1, x + 1, hdr[: w - 2].ljust(w - 2), col(C_HDR))
        unreadable = False
        for i, p in enumerate(procs[: h - 3]):
            gm = p["vram"] + p["gtt"]
            gpu_pct = p["comp"] + p["gfx"]
            row = (f"{p['pid']:>7} {p['name'][:20]:<20} "
                   f"{fmt_mem(gm, 2):>9} {fmt_mem(p['vram'], 2):>8} {fmt_mem(p['gtt'], 2):>8} "
                   f"{fmt_mem(p.get('req', 0), 2):>8} {fmt_mem(p['rss'], 2):>8} "
                   f"{gpu_pct:>5.0f} {p['cpu']:>6.1f} {'●' if p['npu'] else ' ':>3}  {p['cmd'][:max(0, w - 97)]}")
            attr = col(C_VRAM if gm > 0 else C_DEFAULT, bold=gm > 0)
            put(self.scr, y + 2 + i, x + 1, row, attr)
            if p.get("unreadable"):
                unreadable = True
        if not procs:
            put(self.scr, y + 2, x + 2, "no AI-looking processes found (F2 shows everything)", col(C_DIM))
        if unreadable and os.geteuid() != 0 and h > 4:
            put(self.scr, y + h - 2, x + 2, "some processes belong to other users: run with sudo to see their GPU memory (e.g. the ollama service)",
                col(C_DIM, dim=True))

    def draw_footer(self, s, y, W):
        """htop-style function key bar."""
        items = (("F1", "Help"), ("F2", "AIonly" if self.show_all else "AllPrc"),
                 ("F3", "LLMoff" if self.sampler.poll_llm else "LLM on"),
                 ("F7", "Faster"), ("F8", "Slower"), ("F10", "Quit"))
        put(self.scr, y, 0, " " * W, col(C_HDR))
        x = 0
        self._footer_hits = []
        for key, lab in items:
            self._footer_hits.append((x, x + len(key) + 6, getattr(curses, "KEY_" + key)))
            put(self.scr, y, x, key, col(C_DEFAULT))
            x += len(key)
            put(self.scr, y, x, f"{lab:<6}", col(C_HDR))
            x += 6
        src = f"src: {self.sampler.gpu_dev or 'none'} "
        if W - len(src) > x + 1:
            put(self.scr, y, W - len(src), src, col(C_HDR))

    def draw_help(self, H, W):
        lines = [
            f"umtop {__version__} — unified memory top",
            "",
            "VRAM  : GPU carve-out (UMA frame buffer, set in BIOS) in use",
            "GTT   : system RAM mapped for the GPU (llama.cpp/ROCm spill, or",
            "        the whole model when running with small VRAM carve-out)",
            "CPU   : ordinary process memory (anon + kernel), not GPU owned",
            "avail : MemAvailable, what can still be allocated without swap",
            "cache : reclaimable page cache, counted inside avail",
            "        (mmapped GGUF files land here first!)",
            "power : pkg = whole package, GPU and CPU cores from gpu_metrics",
            "tok/s : llama-server /metrics, last finished request; needs",
            "        --metrics. TTFT is that request's prompt time.",
            "        ● after GEN t/s = that server is generating right now",
            "LLM   : GPU MEM / RSS per server are that llama-server's own",
            "        process (or ollama's runner); sudo needed for other users",
            "GPU%  : per-process gfx+compute engine time from drm fdinfo",
            "NPU   : XDNA accel device power state; ● marks procs using it",
            "",
            "F10 q quit       F7 F8 or - + sample interval",
            "F2 a  all / AI processes     F3 o  LLM server polling",
        ]
        bw = max(len(l) for l in lines) + 4
        bh = len(lines) + 2
        y = (H - bh) // 2
        x = (W - bw) // 2
        for i in range(bh):
            put(self.scr, y + i, x, " " * bw, col(C_DEFAULT))
        box(self.scr, y, x, bh, bw, "help (F1 to close)")
        for i, l in enumerate(lines):
            put(self.scr, y + 1 + i, x + 2, l, col(C_DEFAULT, bold=(i == 0)))


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="umtop — htop for AI workloads on AMD unified-memory APUs")
    ap.add_argument("-V", "--version", action="version", version=f"umtop {__version__}")
    ap.add_argument("-i", "--interval", type=float, default=1.0, help="sampling interval in seconds (default 1.0)")
    ap.add_argument("--demo", action="store_true", help="synthetic Strix Halo data (for testing the UI anywhere)")
    ap.add_argument("--no-llm", action="store_true", help="don't poll ollama / llama-server HTTP endpoints")
    ap.add_argument("--llama-port", type=int, action="append", default=None,
                    help="llama-server port(s) to poll for /slots and /metrics (default: auto-discover)")
    ap.add_argument("--once", action="store_true", help="print one JSON sample and exit (no UI)")
    args = ap.parse_args()

    sampler = DemoSampler() if args.demo else Sampler(poll_llm=not args.no_llm, llama_ports=args.llama_port)
    if args.once:
        sampler.sample()
        time.sleep(1.5 if sampler.poll_llm else 0.5)
        s = sampler.sample()
        s["procs"] = [p for p in s["procs"] if p["ai"]][:20]
        print(json.dumps(s, indent=1, default=str))
        return
    os.environ.setdefault("ESCDELAY", "25")
    try:
        curses.wrapper(lambda scr: UI(scr, sampler, args.interval).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
