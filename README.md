# umtop — unified-memory top

A htop-style monitor for LLMs running on unified memory boxes.

On these machines the CPU and GPU share one pool of RAM, so the usual tools don't
answer the questions that matter: *how much memory has the GPU taken, which model
is using it, how fast is it generating, and what is it costing in power?* umtop
shows all of that on one screen.

## Features

- **Unified memory gauge**: VRAM, GTT (system RAM mapped for the GPU), ordinary
  CPU memory, page cache and free memory in one stacked bar. It shows which loaded model
  is using how much GPU memory.
- **LLM servers panel**: every running **llama.cpp** `llama-server` and **Ollama**
  model, found automatically. For each one it shows prompt and generation tokens/s,
  time to first token, queue, slots, context used, and the server process's
  own GPU memory and RSS.
- **GPU / NPU / CPU panel**: GPU utilisation, VRAM and GTT, clocks, temperature,
  power (package, GPU and CPU cores), XDNA NPU state, CPU load, and a per-core
  grid laid out by CCD and SMT thread.
- **History graphs**: memory, GPU and CPU utilisation, and power over time.
- **Process table**: per-process GPU memory (VRAM + GTT), RSS and GPU engine time,
  either AI-related processes only or all processes.
- **htop-style controls**: function-key bar, clickable with the mouse.

Uses **only the Python standard library**. There is nothing to `pip install` to run it.

## Requirements

- Linux with the `amdgpu` driver
- Python 3.8 or newer
- Optional: Ollama and/or llama.cpp `llama-server` for the LLM panel

## Running

```sh
python3 umtop.py            # run it
python3 umtop.py --demo     # synthetic data, to try the UI on any machine
sudo python3 umtop.py       # see GPU memory of processes owned by other users
```

| Option | Meaning |
|---|---|
| `-i`, `--interval SECS` | sampling interval (default 1.0) |
| `--demo` | synthetic Strix Halo data, no hardware needed |
| `--no-llm` | don't poll Ollama / llama-server |
| `--llama-port PORT` | poll these llama-server ports instead of auto-discovering (repeatable) |
| `--once` | print one sample as JSON and exit |
| `-V`, `--version` | print the version and exit |

### Keys

| Key | Action |
|---|---|
| `F1` / `?` | help |
| `F2` / `a` | toggle AI-only / all processes |
| `F3` / `o` | toggle LLM server polling |
| `F7` `F8` / `-` `+` | faster / slower sampling |
| `F10` / `q` | quit |

The function keys in the bottom bar can also be clicked.

## Building a native binary

umtop is released as source. You can run `umtop.py` directly, or compile it into a
single self-contained binary with [Nuitka](https://nuitka.net/):

```sh
# build dependencies
sudo dnf install gcc patchelf python3-devel python3-pip     # Fedora
sudo apt install build-essential patchelf python3-dev python3-pip   # Debian / Ubuntu
python3 -m pip install --user nuitka

./build.sh
sudo install -m755 umtop /usr/local/bin/umtop
```

### Seeing other users' GPU usage without sudo (optional)

Per-process GPU memory and engine time come from `/proc/<pid>/fdinfo`, which the
kernel only lets the process owner or root read. Services such as Ollama usually
run as their own user, so without root their GPU columns show `?`. umtop then
falls back to Ollama's own figures where it can. To let **the compiled binary
only** read them without sudo:

```sh
sudo setcap cap_sys_ptrace,cap_dac_read_search+ep /usr/local/bin/umtop
```

- Only do this on the compiled binary, **never on the `python3` interpreter**,
  because that would give the capability to every Python script.
- Anyone who can run the binary gets this read access, which is reasonable on a
  single-user workstation and not on a shared one.
- Re-run `setcap` after every rebuild or reinstall: replacing the file removes it.

## LLM server notes

- **llama.cpp**: start `llama-server` with `--metrics` to get prompt t/s, TTFT and
  queue length. Without it, umtop still shows live generation speed from `/slots`.
  In router mode, the per-model servers the router starts are picked up
  automatically.
- **Ollama**: loaded models come from `/api/ps` (port 11434). Each model is matched
  to its runner process by model digest, which gives generation speed and the
  runner's own memory. Ollama doesn't start runners with `--metrics`, so prompt t/s
  and TTFT aren't available.

## About the Author & UKAIC

This tool was built independently by Giles Hamlin, CTO of the [UK AI Council (UKAIC)](https://ukaic.org/)—the independent, not-for-profit membership body uniting people shaping, building, and using artificial intelligence across the UK.

*Note: This is a personal open-source project and is not an officially endorsed or supported UKAIC product.*

## Contributing

Issues and pull requests are welcome. Contributions are accepted under the same
licence as the project (GPL-3.0-or-later).

## Licence

umtop is free software: you can redistribute it and/or modify it under the terms of
the **GNU General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.**
See [LICENSE](LICENSE) for the full text.
