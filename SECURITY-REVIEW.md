# Security review: GGUF and drafter-pack ingest

Reviewed on `local-fixes`, based on `origin/main` at `781d7d55a` (2026-12-03).
Scope: the paths that read a model, a drafter pack, or a control-vector file an
attacker could have written, plus the app's new network and persistence surface.
Method: read-only source audit with the compiler used for the local build
(MSVC 14.44, CUDA 13.5.37, RTX 4070 Ti SUPER `sm_89`).

**Bottom line: nothing here is malicious and nothing sends your data anywhere.**
The engine makes no network calls. Model and engine downloads are pinned by
SHA-256 and byte count. The delta we just took adds no third-party GitHub
Actions and no new third-party packages; one workflow changed, and it is a
guarded conditional compile. No prompt-injection wording was found in any added
documentation. What follows are defects of the "a hostile file can make the
loader read or write too far" family, and two by-design notes.

Build and run Strata from source as you do now. Loading a GGUF, drafter pack or
control-vector file from someone you do not trust is the case to avoid until the
rows below are fixed upstream.

## Findings on current `origin/main`

| # | Severity | File | Lines | Vulnerability | Fixed on this branch |
|---|----------|------|-------|---------------|----------------------|
| 1 | 🟠 HIGH | `engine/src/core/dflash2.cpp`, `engine/sycl/src/core/dflash2.cpp`, `engine/metal/src/engine/dflash2.inc` | 194-245, 115-119, 155-164 | The DF2P drafter pack's index is parsed with signed `%lld` and cast to `uint64_t`, and the blob size is `max(total, off + bytes)`, which can wrap. The allocation is then too small for the `_fseeki64`/`cudaMemcpy` and the tile kernel's `rows`/`cols`, which are never checked. | Yes — `engine/include/strata/core/df2_pack_guard.hpp` + `df2_pack_guard_test.cpp` |
| 2 | 🟡 MEDIUM | `engine/metal/src/gguf_lite.cpp` | 97-113 | Tensor `offset` and `bytes` are read from the file and never compared with it; `bytes` comes from `n * block_bytes` with no check on the product. Every consumer ([`engine/metal/src/engine/stream.cpp`](engine/metal/src/engine/stream.cpp), [`engine/metal/src/hy4flash_gguf/model.cpp`](engine/metal/src/hy4flash_gguf/model.cpp)) takes them straight to `pread`. | Yes — `engine/metal/src/gguf_tensor_bounds.h` + `metal_tensor_bounds_test.cpp` |
| 3 | 🟡 MEDIUM | `engine/metal/src/gguf_geometry_ref.cpp` | 10-14 | The reader asks `type_geometry` about every tensor type id in a file; the ref answer follows `ref::block_bytes`, which answers an unknown id with `exit(2)`. A four-byte number in a GGUF ends the process that is loading it. | Yes — gated on `ref::type_name`, reported as unsizeable |
| 4 | 🟡 MEDIUM | `engine/src/inkling2/ink_gguf_loader.h` | 353-376 | `tensor_ptr()` / `read_tensor_f32()` dequantise `rows * cols` from `tensor_data()` with no `in_bounds()` call, unlike the CUDA/HIP reader, which validates at construction. Reachable only with the optional `STRATA_BUILD_INKLING2` component. | No — reported upstream, not fixed here |
| 5 | 🟡 MEDIUM | `terminal/serve/server.py` | 3615-3629 | The vision image-URL fetch has no host filter or scheme allowlist; only the response size is capped. Loopback-only by default, so this needs a server the user already exposed. | No |
| 6 | ⚪ LOW | `app/host/server/visual-browser.mjs` | 67, 192-245, 414-438 | The new agent browser blocks cloud-metadata hosts with a denylist, so `127.0.0.2`, `[::ffff:169.254.169.254]`, RFC1918 ranges and DNS-rebinding names pass. It launches with `--remote-allow-origins=*` and `--disable-gpu-sandbox`. Mitigated: headless, fresh temporary profile, sandbox enabled, and the engine and shell-bridge ports are in `forbiddenPorts`. | No |
| 7 | ⚪ LOW | `app/desktop/src-tauri/src/shell.rs` | `apply_autostart` | The new `POST /shell/autostart` writes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` with no OS consent prompt, so an agent that reaches the host can persist a path at user scope. Written as an argv array (no shell injection); the bridge is loopback with a bearer token. The comparable new admin tool always shows UAC. | No |
| 8 | ⚪ LOW | `engine/src/image/vae/safetensors_lite.hpp` | 195-214 | Header data offsets are never compared with the real data section, so a file can ask for a huge allocation or a short read. No out-of-bounds write: the read length and the `fread` result are matched. | No |
| 9 | ⚪ LOW | `app/host/server/agent/admin-tool-mcp.mjs` | 111 | The new `run_as_administrator` tool spawns PowerShell with `-ExecutionPolicy Bypass`. Opt-in in Settings → Tools, UAC prompt per call, Plan mode refuses, Manual mode shows the approval card, the command goes to a temporary script rather than a command line. By design; noted for completeness. | No |
| 10 | ⚪ LOW | `app/host/server/local-share.mjs`, `app/host/server/request-guard.mjs` | 27, 104-106 | The shared-model route answers with `Access-Control-Allow-Origin: *`. Deliberate (any local page may use a model you chose to share); `request-guard.mjs` is the DNS-rebinding guard that closes the host-header gap. | No |

Findings 1-3 are the ones this branch fixes. Finding 4 is the same bug class in
a component most builds do not compile; it is written up for an upstream issue
rather than patched here, so this branch stays a set of things we actually run.

## What was checked and found clean

- **Engine network egress.** None. No socket, HTTP or DNS call in `engine/`.
- **Download integrity.** Every pinned model source carries a SHA-256 and a
  byte count, and the new Ling / `ling32` family is no exception
  ([`terminal/strata_control/ling32_family.py`](terminal/strata_control/ling32_family.py):
  `FILES`, `sha256_of`, the http-part fetch). The app update feed keeps the same
  minisign public key and endpoint, and the new staged `download` / `apply`
  split keeps the signature check.
- **New parsers.** The Ling32 artifact reader validates its section table and
  every tensor against the section length, and enforces the exact expected byte
  count before dequantising
  ([`engine/src/ling32/ling32_file.cpp`](engine/src/ling32/ling32_file.cpp),
  [`engine/src/artifact/strata_reader.cpp`](engine/src/artifact/strata_reader.cpp)).
  Residual: a declared huge `bytes` can reach `resize()`, which is an
  allocation-failure refusal.
- **GitHub Actions.** Exactly one workflow changed in the 1,052 commits
  (`intel-runner.yml`, a guarded conditional compile). All action refs are
  official `actions/*`. `intake.yml` uses `pull_request_target`, but only ever
  checks out `github.event.repository.default_branch` with
  `sparse-checkout: .github/scripts`; no pull-request-authored code runs, and no
  pull-request text is interpolated into a `run:` step.
- **Committed binaries.** 95 new binary files, all 98 KB or smaller, all
  dequant, format or image test vectors. No executables, no archives.
- **Dependencies.** Version bumps `0.2.23` → `0.2.25` only. No new
  third-party package in any manifest.
- **Prompt injection.** Every added documentation and comment line in the delta
  was scanned for instruction-override wording. Nothing found.
- **Credential handling.** API keys stay in the environment or a file the user
  chooses; `/shell/status` masks the key; no new read of a browser, agent or
  shell credential store.

## Validation

Passed, on this branch (Windows 11, Ryzen 9 7945HX, MSVC 14.44.35207, CUDA
13.5.37, RTX 4070 Ti SUPER):

- `engine/tests/core/df2_pack_guard_test.cpp` — compiled with `cl /W4 /utf-8`
  and run: all cases pass.
- `engine/tests/core/metal_tensor_bounds_test.cpp` — compiled with
  `cl /W4 /utf-8` and run: 57 checks, all pass.

Not run: the CUDA / HIP / SYCL / Metal target builds, the full CTest suite, the
Python suites under `terminal/tests/terminal`, model load, server start and
inference. The Metal findings were validated by compiling the bounds logic for
x64; the Metal target itself needs Apple silicon and is left to CI
(`.github/workflows/metal-build.yml`).

## Upstream status

The bounds family is being fixed upstream in the same period: `#6493` added the
control-vector and tensor-table checks to the CUDA/HIP and SYCL readers, and the
delta adds `#6807`, `#6931`, `#6963`, `#6987`, `#6928` and others. Findings 1, 2
and 3 above were not covered by any of them as of `781d7d55a`.
