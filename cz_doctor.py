"""crispz-sdxl: a readable diagnosis for "it does not work".

czp.bat doctor [--remote URL] prints, in plain lines, what a person needs when
czp does not answer as expected: which branch and commit the app folder is on,
which Python and packages, what config.txt says, and above all whether a
running instance answers at the URL czp uses, as which tool, with which
endpoints. Every finding ends with the thing to do. Exit 0 when the instance
answers as crispz-sdxl, 1 otherwise.

Born on 2026-10-31: Mike ran "czp.bat caps" and got tool fooocus2026 with
route local, because no instance answered on 7865 and the local fallback
answered with the engine's identity. Nothing said so in a way a reader
could act on. This file is the answer to that.
"""
import importlib.util
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

import cz_core

EXPECTED_BRANCH = 'wip/crispz-sdxl'
BOOT_LINE = '[crispz] crispz-sdxl 0.1.0 endpoints bound'


def _git(*args):
    try:
        p = subprocess.run(['git', *args], cwd=cz_core.ROOT, capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=10)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def numpy_ok():
    """(ok, version). The pinned stack (torch 2.1, gradio 3.41, onnxruntime 1.18) is
    built for numpy 1.x; numpy 2 makes every one of them fail at import."""
    try:
        import numpy
    except Exception as e:
        return False, f'broken ({type(e).__name__})'
    return numpy.__version__.startswith('1.'), numpy.__version__


def torch_fits_gpu():
    """(state, detail). state: 'ok', 'no_cuda', 'arch_mismatch' or 'no_torch'.
    arch_mismatch: the GPU's compute capability (sm_120 on an RTX 5090) is not
    in torch.cuda.get_arch_list(): torch 2.1 cu121 stops at sm_90, so the kernels
    cannot run. Seen on 2026-12-27. The fix is a cu128 torch (see BLACKWELL_TORCH)."""
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            import torch
            if not torch.cuda.is_available():
                return 'no_cuda', f'torch {torch.__version__} without CUDA (CPU build, or no NVIDIA driver)'
            name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            arch = f'sm_{major}{minor}'
            arches = [a.split('_')[1] if '_' in a else a for a in torch.cuda.get_arch_list()]
            if f'{major}{minor}' not in arches:
                return 'arch_mismatch', (f'{name} is {arch}; torch {torch.__version__} only has sm_'
                                         + ', sm_'.join(arches) + f'. Needed: {BLACKWELL_TORCH}')
            return 'ok', f'{name} ({arch}) with torch {torch.__version__}'
    except ImportError:
        return 'no_torch', 'torch is not installed'
    except Exception as e:
        return 'no_torch', f'torch import failed: {type(e).__name__}: {e}'


BLACKWELL_TORCH = 'pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128'
DEFAULT_TORCH = 'pip install torch==2.1.0 torchvision==0.16.0 --extra-index-url https://download.pytorch.org/whl/cu121'


def recommended_torch():
    """The torch install command for this machine's GPU. Blackwell (sm_100, sm_120:
    RTX 50xx, B200) needs cu128 and a torch >= 2.7; everything torch 2.1 cu121 knows
    (sm_50 to sm_90) keeps the Fooocus pin."""
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            import torch
            if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 10:
                return BLACKWELL_TORCH
    except Exception:
        pass
    return DEFAULT_TORCH


def _module_version(name):
    if importlib.util.find_spec(name) is None:
        return None
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mod = __import__(name)
        return str(getattr(mod, '__version__', 'present'))
    except Exception as e:  # a broken install must not stop the report
        return f'broken ({type(e).__name__})'


MODEL_PATH_KEYS = ('path_checkpoints', 'path_loras')
MODEL_EXTENSIONS = ('.safetensors', '.ckpt', '.pth', '.pt', '.bin')


def config_report(path=None):
    """(lines, problems) about config.txt itself: JSON validity with the line and
    column of the error, and the model folders of path_checkpoints / path_loras
    one by one (Fooocus rejects the WHOLE list when one entry is missing and falls
    back to models/checkpoints without a word a reader can act on). Mike's
    question of 2026-12-27: two folders set, "it does not work", no error shown."""
    path = path or os.environ.get('CRISPZ_CONFIG') or os.path.join(cz_core.ROOT, 'config.txt')
    lines, problems = [], []
    if not os.path.isfile(path):
        lines.append(f'  config.txt      : none at {path} (defaults apply; install.bat creates one from config-sample.txt)')
        return lines, problems
    try:
        with open(path, encoding='utf-8-sig') as f:
            text = f.read()
        data = json.loads(text)
    except ValueError as e:
        lines.append(f'  config.txt      : INVALID JSON at {path}: {e}')
        hint = ('a single backslash in a Windows path (write D:\\\\Github, not D:\\Github), a comma after the '
                'last entry of a block, or a missing quote')
        problems.append(f'config.txt is not valid JSON ({e}): Fooocus and the crispz layer ignore ALL of it and run '
                        f'on defaults. Usual causes: {hint}. Check the line and column above.')
        return lines, problems
    if not isinstance(data, dict):
        problems.append('config.txt must be a JSON object')
        return lines, problems
    lines.append(f'  config.txt      : valid JSON, {len(data)} top-level keys ({path})')
    for key in MODEL_PATH_KEYS:
        value = data.get(key)
        if value is None:
            continue
        entries = value if isinstance(value, list) else [value]
        missing = []
        for entry in entries:
            entry = str(entry)
            if os.path.isdir(entry):
                count = sum(1 for _, _, files in os.walk(entry) for f in files if f.lower().endswith(MODEL_EXTENSIONS))
                lines.append(f'    {key:<16}: {entry}  ({count} model files)')
            else:
                lines.append(f'    {key:<16}: {entry}  MISSING')
                missing.append(entry)
        if missing:
            problems.append(f'{key}: {len(missing)} folder(s) do not exist ({"; ".join(missing)}). Fooocus then drops the '
                            f'whole list and uses its default models folder. Fix the path (check the drive letter, '
                            f'the case does not matter on Windows, spaces do) or remove the entry.')
    if any(k in data for k in MODEL_PATH_KEYS):
        lines.append('    note            : caps list SDXL and SD 1.5 (caps.sd15 names the SD 1.5 files); other '
                     'architectures are hidden and counted in caps.hidden')
    return lines, problems


def probe(url, timeout=4):
    """{'state': 'ok' | 'legacy' | 'foreign' | 'no_endpoint' | 'down' | 'error', ...}"""
    body = json.dumps({'data': ['{}']}).encode('utf-8')
    req = urllib.request.Request(f'{url.rstrip("/")}/run/cli_caps', data=body,
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {'state': 'no_endpoint', 'detail': 'the server answers but has no /run/cli_caps'}
        return {'state': 'error', 'detail': f'HTTP {e.code}'}
    except urllib.error.URLError as e:
        return {'state': 'down', 'detail': str(e.reason)}
    except Exception as e:
        return {'state': 'error', 'detail': f'{type(e).__name__}: {e}'}
    out = ((payload or {}).get('data') or [None])[0]
    try:
        caps = json.loads(out) if isinstance(out, str) else out
    except ValueError:
        return {'state': 'error', 'detail': f'cli_caps did not answer JSON: {str(out)[:120]}'}
    if not isinstance(caps, dict):
        return {'state': 'error', 'detail': 'cli_caps answered something that is not an object'}
    tool = caps.get('tool')
    if tool == cz_core.TOOL:
        return {'state': 'ok', 'caps': caps}
    if tool == 'fooocus2026':
        return {'state': 'legacy', 'caps': caps}
    return {'state': 'foreign', 'caps': caps}


def report(url=None, out=None):
    """Writes the report, returns 0 when the instance answers as crispz-sdxl."""
    out = out or sys.stdout
    problems = []

    def line(text=''):
        out.write(text + '\n')

    line(f'crispz-sdxl doctor ({cz_core.TOOL} {cz_core.VERSION})')
    line(f'  app folder      : {cz_core.ROOT}')

    branch = _git('rev-parse', '--abbrev-ref', 'HEAD')
    head = _git('rev-parse', '--short', 'HEAD')
    if branch is None:
        line('  git             : not a git checkout, or git is missing (cannot tell which version runs)')
    else:
        line(f'  git             : branch {branch}, commit {head}')
        if branch != EXPECTED_BRANCH:
            problems.append(f'the app folder is on branch "{branch}", not {EXPECTED_BRANCH}: run '
                            f'"git checkout {EXPECTED_BRANCH}" in {cz_core.ROOT}, then restart the app')
    has_layer = os.path.isfile(os.path.join(cz_core.ROOT, 'cz_protocol.py'))
    line(f'  crispz layer    : {"present" if has_layer else "MISSING"} (cz_protocol.py)')
    if not has_layer:
        problems.append('cz_protocol.py is missing: this checkout predates crispz-sdxl')

    line(f'  python          : {sys.version.split()[0]} ({sys.executable})')
    np_ok, np_version = numpy_ok()
    line(f'  numpy           : {np_version}{"" if np_ok else "  <- must be 1.x"}')
    if not np_ok:
        problems.append('numpy 2 is installed but torch 2.1, gradio 3.41 and onnxruntime 1.18 are built for numpy '
                        '1.x (every import below fails with "_ARRAY_API not found"). Run install.bat again: it '
                        'installs requirements_versions.txt and requirements_crispz.txt in one pip call, which pins '
                        'numpy 1.26.4; by hand: python -m pip install "numpy==1.26.4" "onnx==1.16.2"')
    for name, why in (('torch', 'the SDXL engine'), ('gradio', 'the app'), ('insightface', 'the faces op'),
                      ('onnxruntime', 'insightface')):
        v = _module_version(name)
        line(f'  {name:<16}: {v or "not installed"}  [{why}]')
        if name == 'insightface' and v is None:
            problems.append('insightface is not installed: cli_faces answers code 1 and caps.supports.faces '
                            'is false until "python -m pip install insightface" in the app\'s Python')
    state, detail = torch_fits_gpu()
    line(f'  cuda            : {detail}')
    if state == 'arch_mismatch':
        problems.append('this torch cannot run on this GPU (compute capability not compiled in): the engine would '
                        'crash at the first generation. Run install.bat again, it replaces torch with a build for '
                        'this GPU; by hand: python -m pip uninstall -y torch torchvision, then ' + BLACKWELL_TORCH)

    cfg_lines, cfg_problems = config_report()
    for text in cfg_lines:
        line(text)
    problems.extend(cfg_problems)
    cfg = cz_core.load_config()
    line(f'  crispz block    : out_dir {cz_core.out_dir(cfg)}, tag {cfg["tag"]}, fake_engine {cfg["fake_engine"]}, '
         f'allow_model_switch {cfg["allow_model_switch"]}')
    if cz_core.fake_engine_enabled(cfg):
        line('  FAKE ENGINE     : on (CRISPZ_FAKE_ENGINE or crispz.fake_engine): placeholder images only')
    try:
        os.makedirs(cz_core.out_dir(cfg), exist_ok=True)
    except OSError as e:
        problems.append(f'the output folder cannot be created ({e})')

    import fooocus_protocol
    url = (url or fooocus_protocol.instance_url()).rstrip('/')
    line(f'  instance url    : {url}  (config cli_protocol.instance_url, env FOOOCUS_CLI_URL, --remote)')
    p = probe(url)
    state = p['state']
    if state == 'ok':
        caps = p['caps']
        eng = caps.get('engine') or {}
        line(f'  instance        : {caps.get("tool")} {caps.get("version")} on {eng.get("tool")} {eng.get("version")}'
             f'{" (FAKE engine)" if eng.get("fake") else ""}')
        line(f'  ops             : {", ".join(caps.get("ops", []))}')
        line(f'  models / loras  : {len(caps.get("models", []))} SDXL checkpoints, {len(caps.get("loras", []))} LoRAs'
             f'{", hidden " + json.dumps(caps["hidden"]) if caps.get("hidden") else ""}')
        line(f'  model loaded    : {caps.get("model_loaded")}, model switch by spec: {caps.get("model_switch")}')
        if not (caps.get('supports') or {}).get('faces'):
            line('  faces           : off on the instance (insightface missing there)')
    elif state == 'legacy':
        line(f'  instance        : Fooocus2026 {p["caps"].get("version")} with the custom-26 endpoints only')
        problems.append('the running app answers as fooocus2026: it was started before the crispz-sdxl branch '
                        'was checked out, or from another folder. Stop it, check the branch above, start run.bat '
                        f'again and wait for the console line "{BOOT_LINE}"')
    elif state == 'foreign':
        line(f'  instance        : another app answers ({p["caps"].get("tool")})')
        problems.append(f'port {url.rsplit(":", 1)[-1]} is used by another crispz app: start Fooocus on a free '
                        'port (--port N) and set cli_protocol.instance_url in config.txt')
    elif state == 'no_endpoint':
        line('  instance        : a web server answers but has no cli_caps endpoint')
        problems.append('something answers on this port without the protocol endpoints: an older Fooocus, or '
                        'another web app. Check the port and the branch of the running app')
    elif state == 'down':
        line(f'  instance        : nothing answers ({p["detail"]})')
        problems.append('no app is listening at this URL. Start run.bat (or boot_check_rtx5090.bat) in the app '
                        f'folder, wait for "{BOOT_LINE}" in its console (torch takes 30 to 60 s), then try '
                        'again. Started on another port: czp.bat doctor --remote http://127.0.0.1:PORT')
    else:
        line(f'  instance        : error ({p["detail"]})')
        problems.append('the instance answered something unexpected, see the line above')

    line()
    if problems:
        line(f'{len(problems)} thing(s) to fix:')
        for n, text in enumerate(problems, 1):
            line(f'  {n}. {text}')
        return 1
    line('All good: czp.bat caps / gen / edit / faces will run on this instance.')
    return 0


def main(url=None, out=None):
    try:
        return report(url, out)
    except Exception as e:  # the doctor itself must never die silently
        (out or sys.stdout).write(f'doctor failed: {type(e).__name__}: {e}\n')
        return 1


def main_cli(argv):
    if argv[:1] == ['--torch-check']:
        state, detail = torch_fits_gpu()
        print(f'[doctor] {detail}')
        return 1 if state == 'arch_mismatch' else 0
    if argv[:1] == ['--torch-recommend']:
        # The pip command for THIS GPU, from torch's own view of it (needs the old torch
        # still installed): nvidia-smi parsing in a batch file is fragile (the comma of
        # "csv,noheader" is a for /f separator; Mike's third run, 2026-12-27).
        print(recommended_torch())
        return 0
    if argv[:1] == ['--torch-state']:
        # One word on stdout for the install scripts (ok, no_cuda, arch_mismatch,
        # no_torch), the detail on stderr. A batch file reads it with for /f: the
        # chained "a && b || (c)" of the first version silently kept a torch that
        # could not run (Mike's second install.bat run, 2026-12-27).
        state, detail = torch_fits_gpu()
        print(f'[doctor] {detail}', file=sys.stderr)
        print(state)
        return 0
    if argv[:1] == ['--numpy-check']:
        ok, version = numpy_ok()
        print(f'[doctor] numpy {version}')
        return 0 if ok else 1
    return main(argv[1] if len(argv) > 1 and argv[0] == '--remote' else (argv[0] if argv else None))


if __name__ == '__main__':
    sys.exit(main_cli(sys.argv[1:]))
