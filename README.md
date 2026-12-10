# Local inference provider

Manual, loopback-only inference for native Windows **llama.cpp / LFM2.5** and **NInfer / Swift XXS**. One shared controller owns **one engine process and one inference stream**. Requests queue FIFO; selecting another model stops and waits for the current engine before starting its replacement. After **300 seconds without active or queued work**, the owned engine exits. Model listing and status polling neither load a model nor reset residency.

## Windows monitor and tray controls

Double-click **`Monitor.cmd`** in the checkout, or run:

```powershell
.\Provider.ps1 -Operation Monitor
# Direct equivalent:
powershell.exe -NoProfile -STA -File .\Monitor.ps1
```

Requires native Windows PowerShell 5.1, Python and the existing provider configuration; WPF and WinForms are included with Windows. Opening the monitor **does not start the listener or load a model**. **Start listener**, **Load selected model**, **Stop**, **Restart** and **Unload** use `Provider.ps1` and the shared identity/busy checks. Start leaves models lazy; stopping is refused during work. No service, task or autostart is installed. Closing/minimizing hides to the tray; **Exit monitor** disposes the monitor and leaves the provider running. Requests from agents still select their existing model aliases and defaults.

### Explicit model controls and GPU memory

Choose **Model to load**, then **Load selected model**. The picker comes from the verified listener's actual catalog, independently of the metrics filter; changing it alone performs no load and changes no default/profile/registration. Load starts the selected engine through the same `Controller` readiness path as inference, **without synthetic generation or request/token accounting**. It fails promptly while existing work is active/queued or unloading; it never jumps the FIFO. Once a load reserves the shared lease, new inference can queue behind it. Startup failure cleanup retains that lease until the owned process is stopped. Switching stops/waits for the old engine before starting the replacement. Loading an already-ready selection does not respawn it. **Unload model** releases the currently owned model, not an unrelated picker choice, and keeps the listener available.

The window distinguishes the picker, controller selected/last profile, and **Loaded** residency. `loaded_model` is an alias only when the owned process is alive and ready; it is `null` while unloaded/loading/unloading/error. An owned PID during loading is not a ready-model claim. Loading/busy, selected-model cooldown, qualification, unverified/stale status and an outstanding control disable the appropriate controls. Failed operations report failure, never force-stop or automatically retry. Explicit Load completion begins the same five-minute idle clock; status/catalog/metrics/GPU polling cannot retain residency.

### Save / Apply selected-model total context

The selected model has an **exact integer total-context editor** (input plus output), with separate **saved total**, **actual ready-runtime context**, allowed range and qualification labels. Enter `171000` for Swift/NInfer and choose **Save / Apply context**. Nothing is rounded to a power of two or pool-block multiple. Supported configuration ranges are **16,384–262,144 for NInfer** and **8,192–131,072 for llama.cpp**; these are validation bounds, **not tested capacity/quality promises**. `171000` is not supported for the Llama profile contract and is refused rather than changed.

Save/Apply is **idle-only**: existing active/queued work, loading/unloading, another control, qualification or stale/unverified identity prevents it. The controller reserves the same global exclusive owner used for inference; new inference is refused while a context save is reserved, including the frontend-admission/controller-acquire race. It stops and **waits for the old owned engine**, saves the context, updates the live catalog/profile identity and leaves residency **unloaded/lazy**. The next explicit Load or real work uses that exact saved context through ordinary readiness verification; no synthetic generation, listener restart, inference accounting or automatic retry is performed.

Persistence is the fixed **`state/context-overrides.json`**, keyed by configured model alias and source-profile SHA-256. Source profiles, primary/default selection, unrelated models, weights, MTP, KV precision, memory admission policy and the **300-second idle setting** are not rewritten. NInfer updates matching `--max-context` / `--kv-capacity`; Llama updates its real `--ctx-size`. Config loading reapplies saved overrides after restart. Overrides are bounded to 64 KiB / 128 models, written using a same-directory exclusive temporary file, file flush/fsync and atomic replace, with cooperating-writer locking and preimage/source checks. Symlink/reparse-point paths and aliased files are refused; this is not a defense against a malicious same-user directory-swap race. A stale lock after a crash requires inspection, not automatic deletion. Empty, malformed, oversized or source-conflicting saved settings fail closed and are preserved for diagnosis.

`POST /admin/context` accepts only `{"model":"exact-catalog-alias","context_size":171000,"expected_context_size":131072}`. Both values must be JSON integers (not booleans, strings or floats); the expected saved total prevents stale-editor overwrites. Unknown fields/paths are rejected. Invalid values return 400, busy/stale/source/settings conflicts 409, qualification or write failures 503. A failed save can have already unloaded the old runtime, but does not claim the new configuration was saved; refresh status before an explicit retry. `/status` and `/v1/models` expose the effective saved capacity immediately, independently of residency. Runtime context is null unless the owned model is ready; readiness still rejects an engine's mismatched **logical context** rather than silently accepting a rounded pool capacity.

**Saving is not qualification.** Saved custom totals remain **unqualified**, including after restart or a successful readiness-only Load. Allocation, startup, generation, populated-context memory fit and retrieval quality remain separate acceptance layers. Existing profile-defined names/notes retain their original warnings; use the saved/runtime totals rather than an old capacity embedded in a source-profile name. This control deliberately does **not** rewrite OmO registries/defaults: static client context metadata needs an explicit existing identity-safe `register-omo` operation using the effective saved configuration, scoped to the configured owned provider(s); do not replace unrelated registry entries or user routing.

Focused CPU acceptance: `python -m pytest tests/test_context_control.py -q` exercises real fixture-child readiness/stop/wait, exact `171000`, durable restart readback, catalog metadata, reservation races, validation, write failures, safe paths and source conflicts. `python -m pytest tests/test_monitor_contract.py -q` is source/XAML-contract coverage only. On Windows, `powershell.exe -NoProfile -STA -File .\tools\check_monitor.ps1` additionally invokes the **actual WPF Save click and production handler/worker** against leaf transport fixtures; it does not prove live HTTP transport, GPU capacity, generation, quality or interactive-desktop visibility.

**GPU VRAM total / used / free (MiB)** is a current, optional **device-wide** NVIDIA sample, **not memory attributed to the selected/loaded model**. Every returned device is labeled separately; capacities are never combined into a fictitious larger GPU. The stdlib-only `nvidia-smi` query has a one-second process wait, bounded output, no shell/proxy, discarded stderr and a two-second cache (including failure); status reads return the cached snapshot immediately and start at most one background sampler, even on the first poll. Sample age is shown at the status snapshot. Missing/unsupported/malformed/failed telemetry is `null` / **—**, never zero, and never blocks inference or controls. No process-VRAM estimate, raw utility output, command line, prompt or backend error is retained. This display is **not** the admission gate and does not relax `strict-512-64`, context/precision, 16 GiB physical or 512 MiB free-VRAM limits.

```powershell
.\Provider.ps1 -Operation Load -Model 'swift-1.5-qwen3.8-27b-xxs'
# Equivalent identity-checked CLI:
python -m local_provider load --model 'swift-1.5-qwen3.8-27b-xxs'
.\Provider.ps1 -Operation Unload
```

`POST /admin/load` accepts `{"model":"exact-catalog-alias"}` with the existing loopback Host/Origin, JSON/body-size and qualification checks. Unknown/non-string models are rejected before acquiring anything (400); busy work returns 409; startup/cooldown failures return safe 503 metadata. The CLI verifies checkout identity before sending control and reads back the same controller after Load/Unload; redirects are refused. `/status` adds `loaded_model`, `control_operation` (`"load"` or `null`), and `catalog` entries (`id`, `name`, `engine`, `context_size`, `retry_after_seconds`). `active_requests` counts the shared active-work reservation, including explicit loading; the UI labels this explicitly. `gpu` contains `source`, `scope`, `devices` (`index`, `total_mib`, `used_mib`, `free_mib`), `sampled_at` (Unix seconds), `age_seconds`, `error_code`; top-level GPU totals mirror a sole device only, otherwise remain null. These additive fields leave existing metrics SQLite/state and inference framing untouched.

**Verification boundary:** CPU fixture tests cover real child readiness/switch/idle/lease behavior, HTTP ingress, CLI readback and bounded GPU-query failures; source-contract checks cover XAML names/resources. They are not native GPU/UI acceptance. On Windows, run `powershell.exe -NoProfile -STA -File .\tools\check_monitor.ps1` for the native parser, actual WPF shell and synthetic production picker/button/render checks (no model load). Deployment still needs verified source identity, actual VRAM comparison, manual Load/Unload readiness and responsiveness/tray/export checks; if strict admission refuses a load, record that failure/cooldown honestly rather than claim ready or change policy.

The window separates listener health, model residency, active/queued work and live **backend-reported** output counters. Session/lifetime selectors and per-model filters show input, cached input, actually processed prefill, generated/reasoning tokens, weighted prefill/decode speed, end-to-end TTFT and failures. Unknown fields display **—**; counters are never estimated from text length or streamed chunk counts. Live numbers advance only when the backend supplies numerical usage/timing events. Completed-request totals update after full response framing/lease cleanup, not at the first apparent terminal event.

`GET /metrics` is a read-only, identity-bearing loopback snapshot, protected by the same Host/Origin checks. It neither loads nor retains a model. Only admitted inference requests through this frontend are counted; token-count endpoints, rejected ingress and direct backend traffic are excluded. Chat requests request usage and NInfer timing metadata by default, preserving explicit client settings. Backend processing rates are successful paired token/time totals, not averaged per-request rates or generated/end-to-end wall time. NInfer excludes its first generated token from decode timing; llama.cpp uses its own decode numerator. Reasoning tokens are a subset where reported, never added twice. Failed/partial tokens remain labeled in totals but are excluded from successful rate/TTFT denominators.

Persistence uses **`state/metrics.sqlite3`**: session totals reset with a new controller; lifetime per-model totals survive restart. Retention is bounded to 200 recent request records, 128 model aggregate buckets and two rolling metadata JSONL files of at most 1 MiB each. Logs retain safe model/path identifiers, numeric usage/times, UUIDs, completion time and coarse failure codes—**never prompts, responses, tool arguments, credentials or raw backend errors**. Disk/collection failures surface as `metrics_error` and a degraded-metrics warning rather than silent success. A static `state/metrics-incomplete` marker preserves the conservative history-gap warning across restart; successful later recording does not erase missing history. If SQLite is damaged, inference/status remain available while `/metrics` returns 503; the damaged file is preserved, never automatically deleted or repaired. Existing legacy lifecycle logs are separate. **Open logs** opens the ignored state folder; **Export** saves selected counters and recent allowlisted metadata as JSON or CSV. Exports contain no inference content.

### Startup failures and retry protection

A failed model startup records only a bounded, startup-only failure category and exit code, never raw engine output. `/status` exposes `error_code`, `startup_exit_code` and `retry_after_seconds`; the monitor displays the category and wait. Each failed model has a 30-second cooldown so repeated client requests do not continually reload it. Other catalog models remain selectable; an expired cooldown permits the next requested attempt. There is no background retry, context/precision reduction, or memory-policy bypass. A `memory_admission` refusal means the engine rejected the requested allocation under the unchanged strict policy; wait for desktop headroom rather than silently accepting spill. Unknown failures remain `engine_exit`/`unknown`, not a guessed cause.

## Recovery and operational troubleshooting

### Listener, model and monitor are separate states

A running monitor is not a running listener; a healthy listener is not a loaded model; a loaded model is not proof that generation succeeds. Use `Provider.ps1 -Operation Status` to inspect this checkout's listener identity, selected context, owned PID, active/queued work and safe startup diagnostics. Use a bounded real request to verify generation separately. A configured 131072-token window plus a short reply is **not** a new populated-131K qualification.

The model catalog comes from the **deployed configuration**, not from the presence of profile files or this README's example catalog. A recovery can intentionally expose only Swift with `additional_models: []`; that does not establish that LFM assets are installed. Do not restore/download unrelated models or overwrite the selected catalog to match a historical acceptance receipt. Compare local and native configuration explicitly before deploying source changes.

### Diagnose startup failures without a retry storm

1. Read `state`, `error_code`, `startup_exit_code` and `retry_after_seconds`. Wait for the failed model's cooldown before another requested attempt; there is no automatic retry or fallback.
2. Treat `memory_admission` as a strict allocation refusal, not a reason to reduce context/precision, enable offload/spill, close unrelated applications or change the driver. A later successful load establishes recovery, not the cause of an earlier intermittent exit.
3. For `asset_missing` or a deleted deployment, verify the configured external executable, converted model, tokenizer/template and device-profile assets. Restoring the GGUF alone does not restore the converted NInfer model or runtime.
4. Preserve metrics history and damaged files. `metrics_error: null` describes current collection; `history_incomplete: true` still warns about an earlier gap. Never reset the database or remove the warning merely to satisfy an old acceptance fixture's expected request count.

Production lifecycle logs deliberately keep safe categories and output byte counts rather than raw stderr. Missing historical diagnostics cannot establish a cause retrospectively. Keep recovery receipts in ignored `state/` or the external recovery directory; never add weights, binaries, raw engine output or user content to Git.

### Recover external NInfer assets in stages

- **Verify inputs first:** record pinned source/model revisions, download sizes and hashes, converter/toolchain identity and the intended text/MTP recipe. Check what survived before downloading or rebuilding; refuse overwrites and preserve rollback assets.
- **Convert and verify:** verify the original encoded tensor payloads, directory fields, bindings and resources against the pinned inputs. NInfer conversion embeds a generated UUID, so a valid reconstruction can have a different whole-file SHA-256. Record its new hash and the full payload/recipe comparison; never claim historical byte identity or accept a hash mismatch without that comparison.
- **Restore runtime configuration:** the embedded conversion template and the serving chat template serve different roles. For the pinned Swift stack, runtime `chat_template.jinja` and `device-profiles.json` come from the pinned engine's `apps/windows-manager/config`. Verify their identities instead of substituting the metadata/bootstrap template.
- **Build once, observe separately:** a detached native build can outlive its SSH connection or watcher. Watcher timeout, SSH failure or delegation completion is not native build exit. Check the native terminal receipt and process state before restarting anything. CUDA and C++ build phases can have separate progress totals; finishing one phase is not finishing the runtime.
- **Finalize before inference:** require successful build and runtime-finalization receipts, the expected executable and dependencies, verified model/config hashes and an executable help check. Then exercise the actual owned provider path with a bounded real request and matching source/profile identity. Preserve context, precision, single-engine ownership and admission policy.

Keep observation cheap: bounded log tails and compiler PID/CPU samples distinguish activity from a quiet log. Heartbeats alone show liveness, not compilation progress. Avoid repeated whole-tree hashing or unbounded PowerShell collections during polling; audit helpers can themselves consume substantial desktop RAM. For conversion memory evidence, traverse the full workload descendant tree: a Windows venv launcher can hide the actual Python grandchild. Measure physical working sets separately from commit/private/pagefile counters; unknown shared-GPU counters remain unknown, never zero.

### Acceptance boundaries and recovery receipt

The native Swift restoration on **2026-10-17** recorded build and finalization exit **0**, then an exact `SWIFT_OK` reply through the provider with **131072 configured context** and **300-second idle policy**. The bounded request had 50 prompt / 40 generated tokens, 36 of them reported as reasoning; sampled free VRAM stayed at least **1483 MiB** and the conservative physical envelope peaked at **5855031296 bytes**. Its receipt reported all sampled engine shared-memory counters known. This is short-request recovery evidence, not a new full-window, speed, idle-lifecycle or GUI qualification.

Receipts live in the operator's external recovery directory (not part of this repository): `native-build-terminal.json`, `runtime-restored.json`, `artifact-source-verification.json` and `prompt-verdict.json`. They describe that run, not present residency or a permanent memory reservation. The explicit model picker/Load/Unload and device-wide VRAM extension has local fixture/review evidence; **native acceptance and publication of that extension remain pending**. Session-0 WPF rendering or handler tests do not establish visibility, tray behavior or save-dialog acceptance on the user's interactive desktop.

## Selectable models

The following is the repository's multi-model example catalog and historical qualification record, not an inventory of a recovered host. Read the deployed `config/provider.json` and `/v1/models` for available selections.

| OmO selection | Total context | Weights / KV | Status |
|---|---:|---|---|
| `local-llama/lfm2.5-24b-a2b` | 131,072 | UD-Q3_K_XL / FP16 | **RETRIEVAL WARNING:** enabled by explicit choice; near-full-context retrieval failed |
| `local-llama-64k/lfm2.5-24b-a2b-64k` | 65,536 | Same weights / FP16 | Tested fallback: populated retrieval, streaming, completion and dependent-tool probe passed |
| `local-ninfer/swift-1.5-qwen3.8-27b-xxs` | 131,072 | IQ3_XXS MTP / rk4v4-e8 | Approved fallback; real cross-backend switching passed |

Swift uses its approved **131,072 fallback**, rather than the conditional 177,152 maximum. The 177,152 profile refuses startup because touching its device allocation grows shared GPU memory; the strict policy correctly rejects spill rather than silently reducing context. At 131,072, startup admission reports unchanged shared memory, and real **Swift→LFM→Swift** streaming requests passed. Weight/KV precision and the `strict-512-64` policy are unchanged. The 177,152 profile remains on disk; its near-full historical result is not current desktop admission.

**LFM 131K allocates and generates; it is not a clean long-context quality pass.** At 122,864 uncached rendered input tokens with an 8,192-token output reserve, FP16 KV recovered **2 of 3** exact distributed keys. Q8 KV recovered 1/3; Q4 KV recovered 0/3. The OmO display name carries `RETRIEVAL WARNING`. Use the 64K fallback for the passing retrieval point. No hidden prompt rewriting or quality-claim upgrade is performed.

The 64K probe used **57,323 uncached input tokens**, preserved the same output reserve, recovered all three keys, and passed exact short completion and a real fixture-tool round trip. Minimum sampled free VRAM was **2,162 MiB**; conservative physical envelope was **11,832,680,448 bytes**. One probe is neither a coding benchmark nor a measured maximum.

At 131K/FP16 KV, minimum sampled free VRAM was **842 MiB** and the physical envelope was **11,878,154,240 bytes**. Both pass the **512 MiB / 16 GiB** sampled resource limits. These are desktop snapshots, not a permanent OS reservation or a guarantee against future GPU pressure. Commit/pagefile metrics are reported separately from physical RAM. Weight and cache quantization are distinct; the selected lower-bit checkpoint does not replace or remove the original QAD asset.

## Start on Windows

Requirements: Python 3.11+, PowerShell 7, compatible NVIDIA driver, and external runtime/model assets. The provider itself needs no third-party Python packages.

```powershell
git clone <this repository's URL> && cd local-inference-provider
.\Provider.ps1 -Operation Start
.\Provider.ps1 -Operation Status
.\Provider.ps1 -Operation RegisterOmO
```

`Start` launches a normal manual background listener through Windows CIM, outside the invoking SSH/terminal job. It installs **no service, scheduled task or startup item**. Occupied ports are checked, never forcibly cleared. After registration, select the model in a **fresh OmO Native process** or relaunch the user TUI; an already-open session may retain its cached catalog. Defaults/category routing remain unchanged.

```powershell
.\Provider.ps1 -Operation Unload  # Release owned engine; retain listener.
.\Provider.ps1 -Operation Stop    # Release engine and stop this checkout's listener.
```

Stop/unload reject active or queued work. Foreground alternative: `python -m local_provider serve`.

Public API: `http://127.0.0.1:18081/v1`. Owned backend: `127.0.0.1:18082`. Direct clients select the exact catalog alias in the JSON `model` field. Both LFM entries and Swift use the **same listener/controller**, despite separate OmO provider names. Selecting/listing alone does not load the GPU model.

`/status` reports selected model/context, controller and engine PIDs, queue, idle clock and source/profile identity. CLI control verifies checkout identity before sending stop/unload. On Windows the dedicated controller joins a kill-on-close lifetime Job **before** engine creation, so descendants inherit ownership atomically. Unload leaves the controller's Job open. Use the dedicated daemon rather than embedding this lifecycle in an unrelated application's process.

## Configuration

`config/provider.json` selects a primary profile and additional catalog entries with their own deployment roots, loopback ports, timeouts and idle duration. The checked-in file is a starting template: point `deployment_root` at your own external engine/model deployment (the shipped placeholder is resolved relative to the checkout and matches no real installation).

- `profiles/lfm25-ud3-131k.json`: primary 131K window with explicit retrieval warning.
- `profiles/lfm25-ud3-64k.json`: independently selectable 64K fallback.
- `profiles/lfm25-qad.json`: preserved 32K QAD baseline, outside the default selectable catalog.

Profiles use actual backend arguments. LFM keeps full GPU layers, one slot, flash attention, fixed context, `--fit off` and no context shift. Paired FP16 KV is intentional for the selected lower-bit weights. Swift keeps NInfer-specific flags and strict residency policy. Its `rk4v4-e8` format is **not TurboQuant**.

Use Native selections or the API `model` field for catalog switching. Explicit `--profile` overrides are not catalog-aware when an additional model duplicates the selected alias; that separate CLI limitation remains queued.

`omoProvider` gives each profile a distinct Native provider name; its human-readable `name` carries the LFM warning into the picker. Registration preserves unrelated registry bytes and global defaults/category routing, refuses conflicting entries and unsafe paths, creates no credential-bearing backup, and returns nonsecret hashes. In-place writes are verified but are not power-loss crash-atomic.

NInfer rejects forced tool choice combined with explicitly enabled reasoning. Local entries suppress Native's forced opener while preserving automatic tools; LFM does not advertise low/medium/high reasoning-effort control. Explicit direct API requests are forwarded rather than silently rewritten.

## Verification and limits

Fresh Native generation and real `read` tool round trips passed for **both LFM entries and Swift at 131K**, with exact fixture-token output and no assistant errors. Registration was idempotent; unrelated registry data, auth/settings hashes and defaults/category routing were preserved. Existing user TUIs were not reloaded.

The real LFM 131K lifecycle check observed unload after **303.15 seconds**, reclaimed **13,250 MiB** of free VRAM, verified old process exit, then generated from a different PID. Repeated model/status polling did not retain residency. Six real catalog requests passed, including both LFM windows and Swift→LFM→Swift; each replacement verified the old process had exited, selected context and at least 512 MiB sampled free VRAM. The native focused run executed **74 tests: 71 passed, 3 OS-specific skips**; the local focused run passed all 74. Independent core review returned **SHIP**; it did not independently rerun native inference.

Run desired fixture modules explicitly:

```powershell
python -m unittest discover -s tests -p test_controller.py -v
python -m unittest discover -s tests -p test_http.py -v
python -m unittest discover -s tests -p test_omo.py -v
python -m unittest discover -s tests -p test_windows_job.py -v
```

Readiness is backend-specific: NInfer metadata must match model/context; llama.cpp must expose the exact alias and `/props` context. HTTP/SSE forwarding retains the lease through cleanup and withholds terminal success until framing is complete. Startup and invalidation never adopt or terminate unrelated listeners.

Historical Swift evidence observed **301.34-second** idle eviction, **13,734 MiB** VRAM reclamation, exact process exit and generation from a new PID. Its populated capacity snapshot passed at 177,152 total / 168,944 uncached input / 8,192 output reserve. These receipts are neither fresh LFM lifecycle evidence nor a permanent desktop-capacity guarantee.

Current acceptance fixtures/results belong under ignored `state/`. Live qualification performs real inference; listing/status/registration do not. Headless Native must close redirected stdin (`<NUL` or `stdin=DEVNULL`) so the client reaches generation. Never infer coding quality from throughput or a single retrieval probe.

## Bounded performance qualification

`tools/qualify_performance.py` is an opt-in native-Windows experiment, not an automatic tuner or model-registration command. Without `--run`, it starts nothing. It uses the existing controller, FIFO, loopback ports and Windows process ownership; occupied ports are refused. Arrange an identity-checked, idle manual handover and start the native PID-scoped memory monitor before execution. Ordinary work/admin requests receive 503 during qualification; model/status reads remain available. The public qualification label is admission isolation, not authentication, and is never forwarded to the engine.

```powershell
# Inert inspection; no model allocation or inference.
python -B tools/qualify_performance.py --help
```

Live invocation requires explicit `--config`, `--baseline-profile`, `--memory-log` and a new `--state-dir`; optional `--proposal-model` requires its matching verification receipt. The default cumulative cap is 4,500 seconds, with at most 1,800 for tuning and 2,700 for confirmation/context. A deployment-scoped `performance-gpu-budget.jsonl` and active claim prevent changing the result directory from resetting spend. `--resume-budget` explicitly reuses only an intact, cleanly closed campaign and preserves total and phase spend; incomplete cleanup remains refused and retains its active claim. Closure requires successful listener shutdown, owner cleanup and stopped serving thread; an error is recorded as interrupted rather than closed. With insufficient tuning reservation, explicit continuation can still enter the independently gated context phase; a recorded resource failure continues to block that phase. Result directories retain their own evidence and campaign reference.

Candidate copies preserve target/MTP weights, `rk4v4-e8`, `strict-512-64`, loopback and the 300-second idle policy. Optional `--proposal-first` records an explicit tuning-order amendment without changing the budget or profile settings. The indexed head and other 64K knob trials use the matched `speed64k` control through tuning and held-out confirmation; only the context-window trial compares 64K against `baseline128k`. Control identity and profile hashes are recorded in the manifest/freeze receipts. Warm-up places its nonce in a separate system message and preserves the exact `READY` oracle. Speed-window, prefill-chunk, draft-count and copy-width trials precede a frozen winner's held-out confirmation. Five task classes are scored separately, including exact Unicode/CRLF/final-newline preservation and a real dependent tool result. The code fixture explicitly requests the bounded AST syntax that the offline oracle understands; generated code is never executed. Semantic misses stay failed and incur the full task timeout; mandatory baseline protocol/resource/tool failures stop for diagnosis. Complete held-out coverage is 30 pairs/60 attempts; success counts cannot regress per fixture, each class has a slowdown ceiling, and apparent benefit must exceed preregistered observed variability. Small-sample variability remains descriptive, not a population confidence guarantee.

Startup and inference require fresh bracketed memory samples, matching profile/PID snapshots, the 16 GiB physical envelope and at least 512 MiB free VRAM. Tool-aware token counting translates Chat Completions' nested function envelope to Responses' flat function definitions; generation keeps the original tool schema. Count deadlines remain bounded and HTTP failures retain only numeric status/type metadata, never response bodies. Missing counters remain unknown, never zero. The response lease must quiesce before the idle snapshot. Long-context qualification is separate: three distinct populated documents, a dependent tool task and an actual 8,192-token output tail. A partial phase is provisional. The runner never registers or publishes a profile; fresh supported-client and lifecycle acceptance still precede promotion.

`tools/prepare_proposal.py` is a separate explicit `--run`, CPU-only operation against the pinned installed converter/reader. It refuses overwrites, preserves original encoded objects, resources, bindings and Uses, and verifies each added indexed-head row against the original output head. Converter sidecars remain in owned staging. Its metadata receipt proves artifact identity/row preservation, not runtime speed, RAM/VRAM compliance or coding quality. Proposal use additionally requires the actual runtime `--lm-head-draft` consumer. No new speed or context profile is currently advertised by this work.

### Measured qualification outcome

The matched 64K indexed-head experiment completed 20 tuning attempts. Its five-class charged-latency median ratio was **1.0**, above the required **0.90**; it was not selected for held-out confirmation or promotion. Both arms' exact-edit and reasoning misses remain failures. No speedup or new speed profile is claimed.

The retained Swift **131072-token** profile passed the registered long-context contract: three distinct uncached documents at **122753–122787 rendered input tokens**, a dependent tool round trip, and **122771 input + 8192 generated tokens**, ending with `finish_reason: length`. Generated-token accounting includes **160 reasoning tokens** in that tail. Across these five trials, sampled free VRAM stayed at least **818 MiB** and the conservative physical workload envelope peaked at **6622949376 bytes**, below 16 GiB. Private/commit bytes are a separate metric. These synthetic cases establish the tested contract, not unrestricted coding quality.

The campaign ledger closed at **2485.181903800054 seconds** of its original 4500-second allowance; no allowance was reset. The normal listener was independently read back unloaded, with no active/queued requests or owned backend listener. Defaults and registry selections remain unchanged. CPU-conversion peak RAM is unqualified, 160K is untested, and no kernel change was justified by isolated profiling evidence.

Qualification operational logs/receipts contain metadata; explicitly synthetic response SSE is retained only in the chosen ignored state directory. Credentials, sessions, registries, user prompts and external assets remain excluded from Git.

### Monitor deployment acceptance

The deployed context editor saved exact **171000**, exposed it through `/v1/models`, and preserved it through a listener restart. Native NInfer then rejected startup with **`memory_admission`** (exit 1) under the unchanged strict memory policy. The deployed setting was restored to **131072** through the same API; native readiness and a 105-token generation passed. An attempted save during that generation returned **HTTP 409**. Device-wide telemetry reported 1510 MiB free after the smoke test; this is not peak-memory or populated-context qualification. The 171000 profile remains an explicitly unqualified candidate, not the serving default.

## External assets and provenance

Assets remain outside Git under the `deployment_root` configured for each catalog entry in `config/provider.json` — one external deployment per engine (a llama.cpp layout and a NInfer layout on the reference host).

- llama.cpp: `b11669`, commit `620d2225cc436ab0b001e3200e590e3b286ef9ab`, Windows CUDA 13.4.
- [Unsloth LFM2.5 GGUF](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF/tree/faa77113e93335b63423e9e8d33395f86eaf8946): `LFM2.5-24B-A2B-UD-Q3_K_XL.gguf`, **10,947,100,928 bytes**, SHA-256 `d54834c785c7e265f1cb7375e47aa6f55a0b7cfab75816254c4d2e0c82fd5efc`.
- Preserved official QAD: revision `0912d33141f77e10705345a6732bfd83f0252fdc`, SHA-256 `d1c03f73ecaf61017d70419eec9e5dc0b05d50ae26c23d522829b934fbabf8a5`.
- [Ryan-gsq NInfer](https://github.com/Ryan-gsq/ninfer-16g-5070ti-5080-5090-qwen3.8-27b-gsq-rco): commit `b06908ba3caa4f73269274fc7984b96f16d4295c`.
- Original converted Swift model SHA-256: `daecbc9d7f97e51395198a14a412ae5d5b1719ee2057e7f2aaeb43030e5c4615`. The verified 2026-10-17 reconstruction is `5c4361c92b7a5b6acb7a68b4e0ada434ee09e2d7d85b505a2da7196f0ad0c0cf`; generated UUIDs prevent assuming reproducible whole-file identity. Use the reconstruction's pinned-input/payload verification receipt as well as its new hash.

Lifecycle logs contain metadata and output byte counts, never raw prompts, responses, headers or environments. Weights, binaries, credentials, private registries, user sessions and runtime state stay outside publication.

## License

The original controller code, configuration, tests, and documentation in this repository are licensed under the [Apache License, Version 2.0](LICENSE). The external inference engines, model weights, and other third-party assets are not covered by this license and retain their own terms.
