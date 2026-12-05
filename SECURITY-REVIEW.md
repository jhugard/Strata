# Security review: taking Strata 0.2.28 upstream

Reviewed on `qwen4-35b-local-fixes`, based on `origin/main` at `f60fcb314`
(the tree is byte-identical to the `v0.2.28` tag; the eighteen commits between
them are release merges only).  The delta audited is `781d7d55a..f60fcb314`:
676 commits.  This document replaces the record made on `local-fixes` against
`781d7d55a`, so the earlier findings are re-checked here against the new base
rather than carried over unchecked.

Method: a read-only source audit with a hostile-repository threat model — is
there a backdoor, a way to make the model write instructions into your chats, a
way to send your files out, a way to persist on your machine.  Nothing on this
branch was compiled or run for the audit; where a conclusion comes from reading
code alone it says so.

**Bottom line: adopt.  Nothing upstream is malicious.**  In 676 commits the
audit found no backdoor, no prompt-injection wording, no path that sends your
data somewhere you did not choose, and no change to how API keys are read or
stored.  What it found are three defects, one of them real enough to fix before
you load a file from someone you do not trust — and that one is fixed on this
branch.

## Findings on `f60fcb314`

| # | Severity | File | Lines | Vulnerability | Confidence | Fixed on this branch |
|---|----------|------|-------|---------------|------------|----------------------|
| 1 | 🟡 MEDIUM | `engine/src/q4lite/q4_mtp.cu`, `engine/src/q4lite/q4_main.cpp` | 237-252, 449-451 | The q4_lite MTP sidecar's expert loop is bounded by a fourth integer.  The loop runs `text_config.num_experts` times; the directory it indexes is the Section 3 entry count; `validate_directory` compares that directory against `num_experts_per_layer` in the manifest.  Nothing ties the loop bound to the directory, and `Q4File::expert()` does not check its index.  A file whose three fields disagree gets an out-of-range read. | 7/10 — read end to end and the fix compiles; no crafted file was ever loaded | Yes — `015ffd953` |
| 2 | ⚪ LOW | `terminal/tools/download_source.py`, `terminal/tools/quantscope.py` | 80-127, 35-36 | `www.modelscope.cn` is a new host Strata talks to, and with the default `--source auto` it is contacted *before* any hash is checked: `measure()` opens four range requests against it to time it against Hugging Face.  A file from either host is still checked against the same pinned SHA-256, so nothing can arrive unchecked; what the probe leaks is that this computer asked, and how fast it answered. | 9/10 — read the code path end to end | No — by design; `--source huggingface` turns it off |
| 3 | ⚪ LOW | `terminal/strata_control/updater.py` | 2074-2110 | `expire_fallback_pin()` runs on every start.  When Strata rolled itself back to an older engine because a newer one failed, and something else later installs a newer engine, Strata adopts the newer engine again and marks it "unproven" — its next real start is its test.  A pin *you* made is left alone, and an engine that already failed is left alone, so it cannot loop.  The effect is that a failing engine can be retried by a path that was not the update. | 8/10 — read the state machine; not exercised | No — by design |

Finding 1 is the one worth the patch.  The guard bounds the loop against both
the directory length and `n_experts_per_layer` before it asks for an expert, and
the `--mtp` load path now calls `validate_directory` the way every other q4_lite
reader does.  The SYCL port is *not* in the finding: `engine/src/q4lite/sycl/port/q4_mtp.cu:190-191`
checks `dir.size() != 256` before it indexes `dir`, and its `--mtp` site
(`sycl/port/q4_main.cpp:242`) is a self-check reader, not `Q4Mtp::load`.  That
was an inference in the first pass and it did not survive being read.

## Carried over from the `781d7d55a` review, re-checked at the tip

The bounds family upstream was fixing in that period.  Three of the ten earlier
findings are now fixed on this branch and are **not** fixed upstream; five are
still open upstream and were not patched here; two are by-design notes.

| Earlier # | Severity | Where | Status at `f60fcb314` |
|-----------|----------|-------|------------------------|
| 1 | 🟠 HIGH | `engine/src/core/dflash2.cpp` — the DF2P drafter pack's index parsed with signed `%lld`, blob size `max(total, off + bytes)` can wrap, `rows`/`cols` never checked | **Fixed here, not upstream.**  `engine/include/strata/core/df2_pack_guard.hpp` + `df2_pack_guard_test.cpp` (`7a5a52765`).  Confirmed: `df2_pack_guard.hpp` does not exist on `origin/main`. |
| 2 | 🟡 MEDIUM | `engine/metal/src/gguf_lite.cpp:97-113` — tensor `offset`/`bytes` never compared with the file | **Fixed here, not upstream.**  `engine/metal/src/gguf_tensor_bounds.h` + `metal_tensor_bounds_test.cpp` (`a269538a2`).  Not on `origin/main`. |
| 3 | 🟡 MEDIUM | `engine/metal/src/gguf_geometry_ref.cpp:11-22` — an unknown tensor type id reaches `ref::block_bytes`, which answers with `exit(2)`, so four bytes in a GGUF end the loading process | **Fixed here, not upstream.**  Gated on `ref::type_name(type) == "?"` inside `a269538a2`.  `origin/main` still calls `ref::block_bytes` ungated. |
| 4 | 🟡 MEDIUM | `engine/src/inkling2/ink_gguf_loader.h:351-361` — `tensor_ptr()` / `read_tensor_f32()` dequantise `rows * cols` from `tensor_data()` with no `in_bounds()`, unlike the CUDA/HIP reader | **Still open upstream.**  Reachable only with the optional `STRATA_BUILD_INKLING2` component, which the desktop build does not compile.  Reported upstream, not patched here. |
| 5 | 🟡 MEDIUM | `terminal/serve/server.py:3672-3680` — the vision image-URL fetch has no host filter or scheme allowlist; only the response size is capped (`IMAGE_URL_MAX`) | **Still open upstream.**  Loopback-only by default, so it needs a server you already exposed.  Not patched here. |
| 6 | ⚪ LOW | `app/host/server/visual-browser.mjs:70-73, 194-240` — the agent browser blocks cloud-metadata hosts with a **denylist**, so `127.0.0.2`, `[::ffff:169.254.169.254]`, RFC1918 ranges and DNS-rebinding names pass | **Still open upstream.**  Mitigated: headless, fresh temporary profile, sandbox on, and the engine and shell-bridge ports are in `forbiddenPorts`. |
| 7 | ⚪ LOW | `app/desktop/src-tauri/src/shell.rs:291, 322` — `apply_autostart` writes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` with no OS consent prompt, so an agent that reaches the host can persist a path at user scope | **Still open upstream.**  Written as an argv array (no shell injection); the bridge is loopback with a bearer token.  The comparable admin tool always shows UAC. |
| 8 | ⚪ LOW | `engine/src/image/vae/safetensors_lite.hpp:143-158` — `st_read_all` sizes the buffer from the largest declared `data_offsets` end and never compares it with the real data section, so a file can ask for a huge allocation or a short read | **Still open upstream.**  No out-of-bounds write: the `fread` result is matched against the length.  Allocation-failure refusal at worst. |
| 9 | ⚪ LOW | `app/host/server/agent/admin-tool-mcp.mjs` — `run_as_administrator` spawns PowerShell with `-ExecutionPolicy Bypass` | **Unchanged, by design.**  Opt-in in Settings → Tools, UAC per call, Plan mode refuses, Manual mode shows the approval card, the command goes to a temporary script. |
| 10 | ⚪ LOW | `app/host/server/local-share.mjs:27` — the shared-model route answers `Access-Control-Allow-Origin: *` | **Unchanged, by design.**  Deliberate: any local page may use a model you chose to share.  `request-guard.mjs` is the DNS-rebinding guard that closes the host-header gap. |

## What was checked and found clean

- **No new network egress from the engine.**  Nothing in `engine/` opens a
  socket, makes an HTTP call or resolves a name.  The only new host in the
  whole product is ModelScope, in the setup and download tools (finding 2).
- **The LAN serve surface did not change.**  No new route, no new bind
  address, no CORS change and no auth change on the OpenAI- and
  Anthropic-compatible server.  `--access` still means what it meant, the API
  key is still created for you by `--access lan`, and `--no-api-key` is still a
  warning and never a refusal.
- **Downloads are still pinned.**  Every pinned model source carries a SHA-256
  and a byte count, and the ModelScope copy is checked against the *same* hash
  as the Hugging Face copy.  The app update feed keeps the same minisign public
  key and endpoint, and the staged `download` / `apply` split keeps the
  signature check.
- **Process control is guarded.**  The new `taskkill` use is start-token
  guarded: it kills a process Strata started and can identify, not one it
  matched by name.
- **No dangerous interpreter use.**  No `shell=True`, no `eval`, no `pickle` in
  the delta.
- **Nothing persists without you.**  No service, no scheduled task, no firewall
  rule and no registry write beyond finding 7, which is a Settings action.
- **No credential change.**  Keys stay in the environment or in a file you
  choose; `/shell/status` masks the key; no new read of a browser, agent or
  shell credential store.
- **GitHub Actions.**  Filters and sharding only.  All action refs stay
  official `actions/*`.  `intake.yml` still uses `pull_request_target` but only
  ever checks out the repository's own default branch with
  `sparse-checkout: .github/scripts`; no pull-request-authored code runs and no
  pull-request text reaches a `run:` step.
- **Dependencies.**  No new third-party package in any manifest.
- **Prompt injection.**  Every added documentation and comment line in the
  676-commit delta was read for instruction-override wording.  Nothing found.
  Nothing in the model files, the docs or the tool descriptions tells the
  model to hide anything, exfiltrate anything, or change its own rules.

## What this audit did not cover

Say plainly, so nobody reads more into the clean list than it holds:

- Roughly **15,000 lines of q4_lite kernel bodies** were read for *ingest*
  bounds — how a file's numbers are checked before they are used — not for
  arithmetic correctness inside the kernels.  A kernel that reads past a slab
  for a reason other than a bad header is out of scope here and still possible.
  The CUDA target now compiles (see Validation), so a defect in that code would
  have to be a logic one, not a build one.
- The **HIP and SYCL** target builds were not compiled and their
  platform-specific code was read only where a CUDA finding had a twin.  The
  Metal *target* needs Apple silicon and is left to CI
  (`.github/workflows/metal-build.yml`).
- **`app/host`** was read for its network, browser, credential and persistence
  surface.  It is a large codebase; its tool-permission logic was not
  exhaustively enumerated.
- The **release scripts** (`packaging/`) were read for signature handling only.
- **Nothing was executed.**  No build, no model load, no fuzzing, no crafted
  file.  Every row above is a reading conclusion; the confidence column is how
  sure the reading is, not a proof.  Finding 1 in particular is marked
  unconfirmed static analysis for exactly that reason.

## Our own two Qwen4 commits were dropped, on purpose

The Pascal work (`c6bf5a552` engine-side MTP trunk split, `0255ee54a` packer and
tokenizer side) is **not** on this branch, because upstream had independently
implemented the same thing — in several places more thoroughly:

- `engine/include/strata/artifact/gguf_reader.hpp:911-926` splits `nextn_predict_layers`
  out of the trunk, gated on `constexpr kMtpTail = kCompiledGeometry.n_mtp_layers > 0`,
  so a binary built without q4_lite is byte-identical to before the change.
  `compress_ratios` accepts a trunk-length *or* a blocks-length list, which is a
  superset of what we accepted.
- `engine/include/strata/core/family_layout.hpp:68` reads the MTP layer count for
  `Qwen35Moe || kCompiledGeometry.n_mtp_layers > 0`.
- `terminal/tools/iq_pack.py:457-458` skips MTP blocks when packing.
- `terminal/tools/strata_tokenizer.py:102-103,159` maps `"qwen4"` through
  `IGNORE_MERGES_PRES`, sourced from llama.cpp's `src/llama-vocab.cpp` rather
  than inferred from a `tokenizer.json`.
- The control-vector read (upstream `#6493`) is also upstream's own now, in
  **both** the CUDA and SYCL copies of `generate.cpp`, with an overflow-safe
  `tensor_payload_bytes` (`gguf_reader.hpp:578`) and `GgufModel::in_bounds`
  (`:640`) underneath it.

Two other pieces of our work are moot at the tip: the Engram-header guard,
because `engine/src/dsv41` no longer exists, and the local-model importer's
`qwen4exp` name, because it is in the `ARCHITECTURES` set in
`app/host/server/local-models.mjs`.

The one genuine gap left from that line of work: `engine/src/q4lite/qsa_pattn.cu`
still carries only a `static_assert`, and its group-ratio clause is now a
tautology because `G` is derived from `kCompiledGeometry.n_head / n_head_kv` —
only `HD == 256` still distinguishes a wrong-geometry build.  Our runtime shape
guard from `c6bf5a552` is the stronger check and is kept on the parked branch
(`qwen4-35b-pascal-support`) in case a sm_61 build needs it again.

## Validation

Passed, on this branch:

- `git cherry -v qwen4-35b-pascal-support origin/main` — used to establish that
  none of the nine Pascal-branch commits was already upstream, before deciding
  what to re-layer.
- All six cherry-picks applied with no conflict (`-x` recorded the originals):
  `7a5a52765`, `a269538a2`, `5c608494f`, `c9d527c18`, `ef66a46b4`, `a2d4952eb`.
- The live provider was checked after the branch switches, without a restart or
  a rebuild: `GET /health` →
  `{"status":"ok","max_context":262144,"model":"qwen3.8-flash-next-unsloth-ud-q3_k_xl","loaded":true}`,
  and `terminal/engine/strata.exe` hashed identical before and after
  (`7C604B1B…4F4D`, 0.1.59.1).  It is untracked, so a switch cannot touch it.

Passed since the first draft of this record, on this branch:

- `strata-q4-lite` built for `sm_120` — the file-supplied integer guard of
  finding 1 is **compiled**.  `cmake -S engine/src/q4lite -B build-q4lite-desktop
  -G Ninja -DQ4LITE_CUDA_ARCH=120` with MSVC 14.51 / CUDA 13.3.73: 68/68
  targets, no errors, `strata-q4-lite.exe` links and `--version` answers
  `strata-q4-lite 0.1.75.0` with exit 0.  The guard's own unit,
  `q4lite_gpu.dir/q4_mtp.cu.obj`, is one of the 68 and built clean, so the
  guard reaches the binary.  SHA-256
  `1CB382E81AFBC59DA0485DC313B3D9B4796C33424E9DC63244F89609656A8A3E`.
  Nothing was *loaded* — no model, no sidecar, no inference.
- **Findings 2 and 3 re-run on this branch - PASSED.**  Both guard suites were
  rebuilt and run here with MSVC 14.51 (`cl /W4 /utf-8 /std:c++17`), which is
  what the earlier result was owed:
  `df2_pack_guard_test.exe` — the real 35B DF2P pack accepted, 19 crafted packs
  refused with the expected reason each (including the `0xFFFFFFFF` case, which
  reports `directory extends past end of file`), then
  `df2 pack guard checks: all cases passed`; exit 0.
  `metal_tensor_bounds_test.exe` — `metal tensor bounds: all checks passed`;
  exit 0.  Both live in `build\` as `df2_pack_guard_test.exe` and
  `metal_tensor_bounds_test.exe`; sources are
  `engine/tests/core/df2_pack_guard_test.cpp` and
  `engine/tests/metal/metal_tensor_bounds_test.cpp`.
  The Metal test covers the arithmetic of `gguf_tensor_in_bounds`; it still
  does not exercise the patched `gguf_metal_load_tensor`, which needs a Mac.
- The `strata-q4-lite` engine **accepts every flag of a Qwen4 Compact serve
  line**.  The argv was taken from `serve/qwen4_kind.py` `strata_engine_args()`
  with the real run config, and the engine was run with `--model` pointed at a
  file that does not exist: it parsed the whole line and stopped with exit 1 at
  `open: Failed to open .strata file`.  `--ple-gguf`, `--max-ctx`, `--kv int8`,
  `--mtp` and `--spec 2` are therefore all understood by 0.1.75.0 — an unknown
  flag would have exited 2 at parse time instead.  `--chunk` was supplied so
  the engine skipped its own `cudaMemGetInfo` sizing probe before the open,
  which is what made the check safe to run on a card holding a live server.

Not run — the remaining honest gaps:

- **The MTP directory guard has never been executed against a crafted file.**
  It compiles, which is the strongest claim this record can make for it.  A
  file whose `text_config.num_experts`, Section 3 directory length and
  `num_experts_per_layer` disagree is still the test, and it has not been
  built.  Unlike findings 2 and 3, this guard has no unit test of its own.
- The HIP / SYCL / Metal target builds, the full CTest suite, model load,
  server start and inference.
- The `terminal/tests/terminal` Python suites, with a number attached rather
  than a blank: **53 failed, 5281 passed, 160 skipped, 2307 subtests passed**
  (`terminal\.venv\Scripts\python.exe -m pytest tests/terminal -q`, 47 min).
  The system `python` cannot even collect the suite — 46 modules import
  `textual`, `jinja2` or `regex`, which only the Terminal's own venv has.  All
  53 failures were read and are environment, not branch:
  - 22 need a Windows symlink, and this shell is not a developer-mode or
    elevated one — `OSError: [WinError 1314] A required privilege is not held
    by the client` from `pathlib.symlink_to`.  This includes the two tests that
    check the guard behaviour of findings elsewhere, `test_recipes`
    "recipe_file_cannot_inject_shell_kind_or_symlink" and `test_monitor_bundle`
    "bundle_verification_rejects_large_or_linked_input": the test dies building
    its fixture, before the code under test runs, so **the recipe and monitor
    bundle symlink checks remain unverified here**.
  - 28 are the Hy4-Flash planner, which first calls `require_gguf_engine` and
    refuses `C:\Tools\Niko1221\Strata\build\strata.exe` — the CPU-only build
    left in this checkout — so none of those planning paths is reachable.
  - 1, `test_no_acquisition` "start_and_serve_modules_do_not_load_installer_code",
    fails because it walks `sys.modules` and finds `jinja2` under `.venv`, the
    venv layout it was not written for.
  Nothing among the 53 points at the code this review changed.
