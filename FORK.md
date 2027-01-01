# crispz-sdxl: the crispz family on the Fooocus2026 SDXL engine

Status: lot 4 done, SD 1.5 base model added (2027-01-01), branch `wip/crispz-sdxl`, version 0.1.0 unreleased.
Decisions taken by Mike on 2026-10-31: the Fooocus UI stays, `cli_caps` answers as `crispz-sdxl`.

## What it is

crispz-sdxl is a member of the crispz family (crispz-klein, crispz-flux3, crispz-qwen-edit,
crispz-krea2, crispz-studio) whose engine is SDXL as Fooocus2026 implements it: base and
refiner, styles, inpaint and outpaint, upscale and variation, Image Prompt (IP-Adapter),
FaceSwap, PyraCanny and CPDS, LoRAs, the Civitai browser. The SDXL checkpoints and LoRAs
become reachable with the family UI conventions and the CLI protocol v1, so
crispz-dataset-studio, the `czp` CLI and the other studios can drive them.

What makes an app "crispz" is the protocol: the hidden Gradio endpoints `cli_caps`,
`cli_gen`, `cli_edit`, `cli_faces`, one JSON string in, one JSON string out.

## What Fooocus2026 exposes without its UI (the map)

Fooocus2026 already speaks the protocol as the tool `fooocus2026` (custom-26, 2026-09).
Nothing had to be reverse engineered from `webui.py`:

| Need | Where | Notes |
|---|---|---|
| The generation task | `modules/async_worker.py`, `AsyncTask.__init__` (about 110 positional ctrls) and `worker()` | Stages: `process_prompt`, `apply_image_input` (uov / ip / inpaint / enhance tabs), `apply_vary`, `apply_upscale`, `apply_inpaint`, `apply_outpaint`, `apply_control_nets`, `process_task`, `process_enhance`, `save_and_log` |
| Building that task outside the UI | `modules/task_args.py`, `build(prompt, negative, performance, aspect, output_format, seed)` returns `(args, idx)` | `idx` records the position of every ctrl by name (`aspect`, `base_model`, `lora0_name`, `cn0_image`, `uov_method`, `inpaint_input_image`, `enh0_mask_prompt`...). An empty `AsyncTask(args=probe)` validates the layout |
| Queueing and waiting | `modules.async_worker.async_tasks.append(task)`, then `task.yields` until `['finish', ...]`, results in `task.results` (file paths) | One worker thread, one GPU, one queue, behind the user's renders |
| Spec to task mapping | `fooocus_protocol.py`: `validate_spec`, `build_task_args`, `execute`, `run` | gen (size, steps, LoRAs and `<lora:...>` tags, up to 4 refs as Image Prompt, `detail_faces` / `detail_hands` as Enhance tabs), upscale (factor 1 = Vary, 1.5 / 2 / fast), inpaint (white mask, local prompt) |
| Hidden endpoints of the running app | `webui.py` lines 3269 to 3282: `cli_caps`, `cli_gen` bound to `fooocus_protocol.remote_caps` / `remote_run` | Gradio 3.41, `POST /run/<name>`, out of the queue |
| CLI | `czp.bat` / `czp.sh`, `fooocus_protocol.main` | Routes to the running instance, else loads the backend in process |
| Model lists | `modules/config.py`: `model_filenames`, `lora_filenames`, `vae_filenames`, `embedding_filenames` after `update_files()` (architecture filter: SDXL and SD only) | Empty at import, `launch.py` scans; the CLI must call `update_files()` itself |
| Image Prompt slots | `modules.config.default_controlnet_image_count` (4) | `caps.supports.max_refs` |
| Pipeline entry points | `modules/default_pipeline.py`: `refresh_everything`, `refresh_base_model`, `refresh_refiner_model`, `refresh_loras`, `clip_encode`, `process_diffusion` | Used by the worker; the crispz layer does not call them directly |
| Flags and enums | `modules/flags.py`: `uov_list`, `ip_list`, `inpaint_engine_versions`, `Performance`, `Steps`, `sampler_list`, `scheduler_list`, `sdxl_aspect_ratios` | |
| Outputs and metadata | `modules/private_logger.py` `log()`: `path_outputs/YYYY-MM-DD/<timestamp>_<rand>.<ext>`, `log.html`, fooocus or a1111 scheme, AI provenance XMP (custom-23) | File names are not the family's |
| Faces | `modules/global_faceswap.py` (IP-Adapter face, custom-32), `modules/exact_faceswap.py` (inswapper through the crispz-studio plugin, custom-33), `extras/face_crop.py` | No detection or embedding API comparable to the family `cz_face.py` |
| Civitai | `modules/civitai_api.py`: `search_models`, `download_model_file`, `fetch_recommended_settings`, `fetch_lora_triggers` | Same scope as the family `cz_civitai.py` |
| Ollama | `modules/ollama_describe.py`, `modules/ollama_improve.py` | Same scope as the family `cz_ollama.py` |
| Boot and install | `launch.py` (torch 2.1.0 cu121, Python 3.10 / 3.11), `args_manager.py` (`--listen`, `--port`, `--preset`, `--output-path`), `boot_check_rtx5090.bat/.sh`, `Dockerfile` | |

Measured on the cloud container (Python 3.13, no torch, no gradio): `import modules.config`
takes about 1 s and writes `config.txt`; `modules.async_worker` cannot import (torch).

## SD 1.5 next to SDXL (2027-01-01)

Mike's requirement: the crispz interface serves SD 1.5 and SDXL. Upstream Fooocus refuses
an SD 1.5 base model by one check; `ldm_patched` renders it. The lot 1 rule "the engine
stays as it is" is lifted for this, with four commented changes:

| File | Change |
|---|---|
| `modules/default_pipeline.py` | `base_model_arch()`, `assert_model_integrity()` accepts SDXL and SD 1.5 |
| `modules/config.py` | `checkpoint_arch(name)` from the file header; a path list keeps its existing folders |
| `modules/async_worker.py` | SD 1.5: refs / ControlNets, refiner, fast performances and the inpaint patch switched off with a console line; working size floor 512 instead of 1024 |
| `modules/inpaint_worker.py` | `InpaintWorker(shape_ceil=...)` |

What SD 1.5 runs: gen, edit (img2img), Vary, Upscale, Inpaint (plain latent), Outpaint,
Enhance, SD 1.5 LoRAs, styles, Fooocus V2 expansion. What it does not: Image Prompt,
FaceSwap, PyraCanny, CPDS, refiner, Extreme Speed / Lightning / Hyper-SD, the Fooocus
inpaint patch. `caps.supports_by_arch` says it to clients, results carry warnings.

Bench (cloud container, 4 CPU cores, 15 GB, Python 3.11, torch 2.7.1+cpu,
`v1-5-pruned-emaonly-fp16.safetensors`, through `czp --local` with
`CZP_ENGINE_ARGS=--always-cpu`):

| Test | Result |
|---|---|
| before the change | worker thread dies: "You have selected base model other than SDXL", and czp waited its timeout |
| gen 512x512, 4 steps | ok, 35 s, a recognisable but soft image |
| gen 512x512, 16 steps | ok, 138 s (7.6 s per step), a clean image |
| Vary 0.5 of a 512 image, before the size fix | ran at 1024x1024, 61 s per step |
| Vary 0.5, after | 512x512, 66 s in all |
| Inpaint with a mask | ok, 84 s, plain latent inpaint, the masked area is redrawn |
| gen with refs + Lightning + refiner | ok, 41 s, three warnings, none applied |
| edit (img2img 0.6) | ok, 62 s |

SDXL on the same bench (same day, `juggernautXL_v8Rundiffusion.safetensors`, 24 GB of swap
added, so the timings are pessimistic: two UNet copies swap during an inpaint):

| Test | Result |
|---|---|
| gen 768x768, 6 steps, Speed preset (CFG 7) | ok, 183 s, a burnt and striped image: too few steps for dpmpp_2m_sde at CFG 7, not an engine fault |
| gen 1024x1024, Lightning (4 steps, euler, CFG 1) | ok, 370 s (55 s per step), a clean photographic image: the engine is sound under torch 2.7.1 |
| gen with 1 ref (Image Prompt, IP-Adapter plus) | ok, 547 s, `refs_used: 1`, the subject of the ref comes back in the asked style |
| inpaint with a mask, Fooocus patch v2.6 | ok, 701 s, the object appears in the masked area |
| Vary 0.5 (op upscale, factor 1) | ok, 400 s, a close variant at 1024x1024 |
| edit (img2img 0.7) | ok, 358 s, same subject, the scene follows the prompt |
| a failed download (HTTP 429 on the Lightning LoRA) | the client read "no image file was produced"; now "the engine failed: HTTPError: ..." |

Not measured: any of this on the RTX 5090 (no GPU here), Upscale 1.5x / 2x (tiled pass, too
slow on CPU), FaceSwap, PyraCanny, CPDS, Enhance (`detail_faces`: GroundingDINO + SAM), and
the `faces` op with the real insightface model.

## Architecture decision

The Fooocus engine stays as it is under `modules/`, `ldm_patched/`, `extras/` (except the
SD 1.5 changes listed above). A crispz
layer sits beside `webui.py`, at the repo root like the other family apps:

| File | Role | Lot |
|---|---|---|
| `cz_core.py` | identity, `crispz` block of `config.txt`, output root, `[crispz]` log | 1 |
| `cz_imageio.py` | `out/YYYY-MM-DD/{date}_{tag}_seed{seed}_{w}x{h}.png`, `crispz` chunk, A1111 chunk, `.json` sidecar | 1 (fake engine), 2 (real outputs) |
| `cz_pipeline.py` | `generate(spec, op)` in the family call convention, over `fooocus_protocol.run()`; `FakeWorker` for CPU runs | 1, 2 |
| `cz_protocol.py` | `cli_caps`, `cli_gen`, `cli_edit`, `cli_faces` handlers, caps computed from what runs | 1, 2 |
| `cz_models.py` | SDXL-only model and LoRA lists for caps (headers read, cached) | 2 |
| `cz_doctor.py` | `czp doctor`: readable diagnosis of the app folder and the instance | 2 |
| `cz_face.py` | insightface detection and embeddings (`detect_faces`, `detect_faces_full`, `similarity`), fake detector on CPU | 2 |
| `cz_ui.py` | family tabs: Text to Image / Edit or Image Prompt / Image to Image, refine, upscale / Inpaint, Outpaint / Faces, Settings; shared Model and Advanced column | 3 (done) |
| `cz_backend.py` | RemoteBackend (the running Fooocus app) or LocalBackend (this process), `choose()` | 3 (done) |
| `app.py`, `run_crispz.bat/.sh` | boots the crispz UI on `crispz.ui_port`; binds the endpoints when standalone | 3 (done) |
| `install.*`, `update.*`, `boot_check.*`, `requirements_crispz.txt` | family scripts: venv or python_embeded, torch, requirements, insightface, doctor; `run.*` stay Fooocus, `run_crispz.*` the crispz UI | 4 (done) |
| `tools/smoke_test.py`, `tests/` | CPU tests with the fake engine | 1, 5 |

Why reuse custom-26 instead of a new mapping: the ctrl order of `AsyncTask` is fragile and
is copied in exactly one place (`modules/task_args.py`); a second copy would drift. The fake
engine of lot 1 decodes that same snapshot by name, so the tests exercise the real mapping.

## Feature matrix

| Fooocus feature | crispz tab or protocol op | Lot |
|---|---|---|
| Text to image SDXL (base + refiner, performance presets, Fooocus V2 expansion, styles) | Text to Image tab; op `gen` | 1 (op), 3 (tab) |
| Image Prompt, IP-Adapter, 4 slots | `refs` of `gen`; Edit or Image Prompt tab | 1 (op), 3 (tab) |
| FaceSwap (IP-Adapter face, global face, exact swap) | Faces tab; op `faces` (detection and embeddings), face ref of `gen` | 2 (op, done), 3 (tab) |
| PyraCanny, CPDS | not in the crispz tabs (Fooocus UI) | deferred, no protocol field in v1 |
| Vary subtle / strong | Image to Image tab; op `upscale` factor 1 | 1 (op), 3 (tab) |
| Upscale 1.5x / 2x / fast, upscaler models, face restoration (custom-10) | Image to Image, refine, upscale tab; op `upscale` | 1 (op), 3 (tab) |
| Inpaint | Inpaint, Outpaint tab; op `inpaint` | 1 (op), 3 (tab) |
| Outpaint | Inpaint, Outpaint tab; extra field `outpaint` of op `inpaint` | 3 (done) |
| Enhance (face, hand detail with SAM) | `detail_faces`, `detail_hands` of `gen` | 1 |
| Instruction edit | op `edit`: Vary (Strong) with `denoise`, or inpaint of the mask | 2 (done) |
| LoRAs (5 slots, prompt tags, trigger words) | `loras` of the spec, LoRA panel | 1 (op), 3 (tab) |
| Checkpoint and LoRA lists, architecture filter | `caps.models`, `caps.loras` | 1 |
| Metadata (fooocus / a1111 schemes), AI provenance (custom-23) | `crispz` chunk + sidecar, A1111 chunk kept | 2 (done) |
| Civitai search, download, settings, triggers | Fooocus UI (Models tab); crispz UI reads the lists | 5 if wanted (open question 2) |
| Ollama describe / improve | prompt helpers of the tabs | 5 if wanted |
| Job Queue, X/Y/Z grid, batch input, Asset Browser, wildcards, tag autocomplete, presets, Omost | stay in the Fooocus UI | out of scope for 0.1.0 (open question 2) |
| RTX 5090 boot checks, Dockerfile | `install.*`, `update.*`, `boot_check.*`; Dockerfile exposes 7866 | 4 (done) |

## Lots

1. Plan and skeleton (this lot): `FORK.md`, `cz_core.py`, `cz_imageio.py`, `cz_pipeline.py`
   with the fake engine, `cz_protocol.py` with caps and `gen` (`upscale` and `inpaint` ride
   along since custom-26 maps them), `tests/test_cz_protocol.py`, `config-sample.txt`,
   `CHANGELOG.md`. `edit` and `faces` answer code 3.
2. Engine wrapper and protocol (done 2026-10-31): `edit` (img2img or masked inpaint) and
   `faces` (`cz_face.py`, insightface, fake detector on CPU), real outputs imported into
   the family layout with the `crispz` chunk, the four endpoints bound in the running app
   in place of the custom-26 pair (`cz_protocol.bind_gradio`), `czp` routing to the
   crispz-sdxl answer. Same identity on the czp local route, `czp edit`, `czp faces`,
   `czp doctor`, SDXL-only caps lists. Still to run by Mike on the 5090: `czp.bat doctor`
   until it says "All good", then `czp.bat gen`, `edit`, `faces`.
3. UI (done 2026-12-26): `cz_ui.py`, `cz_backend.py`, `app.py`, `run_crispz.*`, the extras
   (styles, refiner, performance, guidance, sharpness, sampler, scheduler, outpaint) in the
   pipeline and `caps.options`. The Fooocus UI is kept as is; the crispz UI is a second app
   that drives it (one GPU, one queue) or runs standalone. Still to run by Mike:
   `run_crispz.bat --fake` (layout under the real Gradio 3.41), then `run.bat` + `run_crispz.bat`.
4. Install scripts and config (done 2026-12-26): `install.*`, `update.*`, `boot_check.*`,
   `requirements_crispz.txt`, Dockerfile (insightface best effort, port 7866 exposed).
   Windows scripts written blind (no cmd.exe on the CPU machine): Mike runs `install.bat`
   then `boot_check.bat` once.
5. Tests, `tools/smoke_test.py`, README, CHANGELOG, Pinokio launcher repo.

Each lot stops for validation.

## Open questions for Mike

Answered on 2026-10-31: 1 (UI kept), 7 (`cli_caps` answers crispz-sdxl, the engine is named
in `caps.engine.tool`, the czp probe accepts it). Taken as defaults, to confirm: 5 (Fooocus
keeps `path_outputs`, the crispz layer copies into `out/`, `crispz.keep_fooocus_outputs`),
6 (`edit` = Vary Strong with `denoise` 0.6, or inpaint with a mask; `supports.edit` true).

1. Fooocus UI: keep it beside the crispz tabs (proposal: yes, `crispz.keep_fooocus_ui`, so
   nothing of the fork is lost) or replace it in 0.1.0. Answered: kept.
2. Out of scope for 0.1.0 in the crispz tabs: Job Queue, X/Y/Z, batch input, Asset Browser,
   wildcards, tag autocomplete, presets, Omost (proposal: out, they stay in the Fooocus UI).
   Civitai: in the crispz Models panel (lot 3) or later (lot 5)?
3. Refiner and styles: the protocol v1 has no field for them. Done in lot 3 as extra spec
   fields (`caps.extras`), exposed in the Advanced accordion, defaults from the Fooocus config.
4. Port: 7865 (Fooocus, what `czp` and comics2crispz already use) or the family port of the
   other studios?
5. Default output folder: `out/YYYY-MM-DD/` (family) or `../outputs/` (`path_outputs`,
   Asset Browser and `log.html` depend on it). Proposal: Fooocus keeps `path_outputs`, the
   crispz layer renames or copies the final image into `out/` with the family name and chunk.
6. `edit` op on SDXL: Image Prompt + Vary strong (approximate), inpaint with a mask (exact
   but needs a mask), or `supports.edit` false in 0.1.0.
7. Identity on one port: `fooocus_protocol.probe_instance` accepts only `tool == fooocus2026`.
   If `cli_caps` answers `crispz-sdxl`, `czp` and comics2crispz must accept it too (proposal:
   `cli_caps` answers crispz-sdxl with `engine.tool = fooocus2026`, the probe accepts both).

## Measurements

| What | Value | Where |
|---|---|---|
| CPU tests, lot 1 | 32 tests (14 crispz + 18 custom-26) in 0.8 s, Python 3.13, no torch | `tests/test_cz_protocol.py`, `tests/test_protocol.py` |
| CPU tests, lot 2 | 49 tests in 1.5 s (edit, faces, remote route, binding, import of a Fooocus file) | `tests/test_cz_protocol.py`, `tests/test_cz_face.py`, `tests/test_protocol.py` |
| CPU tests, lot 2 bis | 58 tests in 1.8 s (czp local route, SDXL filter, doctor) | `tests/test_protocol.py`, `tests/test_cz_models.py`, `tests/test_cz_doctor.py` |
| CPU tests, lot 3 | 75 crispz tests in 2 s (backends, UI specs and callbacks, layout with a fake gr, extras, outpaint) | `tests/test_cz_backend.py`, `tests/test_cz_ui.py` |
| Gradio 3.41.2 on Python 3.13 | does not install (markupsafe wheel), so the real layout is untested here | lot 3 validation by Mike |
| crispz UI under the real Gradio 3.41.2 (bench venv, Python 3.11, 2027-01-01) | `cz_ui.build` ok, 139 components, page served, `cli_caps` and `cli_gen` answer over HTTP with the fake engine | `app.py --fake` equivalent |
| Lot 4 scripts | bash -n green on the 5 .sh; .bat files unrun (no cmd.exe here) | `tests/test_cz_scripts.py` |
| install.bat, first run on the 5090 (2026-12-27) | torch 2.1 cu121 installed (no sm_120), insightface pulled numpy 2.2.6 and broke the stack | fixed: one pip call, numpy and onnx pinned, Blackwell detection, doctor checks |
| Mike's library, czp local route, empty arch cache | 154 checkpoints and about 2500 LoRAs listed, SD 1.5, SVD, Flux, Qwen, Z-Image, Wan, Krea included | motivated `cz_models.py` |
| Real engine, 5090 | not measured yet (no GPU in the cloud session) | lot 2 validation by Mike |
| Fake render | 256x320 placeholder, under 50 ms | `cz_pipeline.FakeWorker.render` |
