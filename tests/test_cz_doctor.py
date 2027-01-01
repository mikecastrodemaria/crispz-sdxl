"""crispz-sdxl: czp doctor against fake instances (down, legacy custom-26,
crispz-sdxl, another crispz app), on CPU.

Run:  python -m pytest tests/test_cz_doctor.py -q
"""
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.argv = sys.argv[:1]

import cz_doctor  # noqa: E402
import fooocus_protocol as P  # noqa: E402


class Instance(BaseHTTPRequestHandler):
    caps = None  # dict answered by cli_caps, or None for a 404

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if self.path != '/run/cli_caps' or Instance.caps is None:
            self.send_response(404)
            self.end_headers()
            return
        b = json.dumps({'data': [json.dumps(Instance.caps)]}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)


class TestDoctor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), Instance)
        cls.url = f'http://127.0.0.1:{cls.httpd.server_address[1]}'
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.tmp = tempfile.mkdtemp(prefix='czdoc_')

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def run_doctor(self, url):
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {'CRISPZ_OUT_DIR': self.tmp, 'CRISPZ_FAKE_ENGINE': '0'}):
            code = P.main(['doctor', '--remote', url], out=buf)
        return code, buf.getvalue()

    def test_nothing_listening_says_to_start_the_app(self):
        code, text = self.run_doctor('http://127.0.0.1:9')
        self.assertEqual(code, 1)
        self.assertIn('nothing answers', text)
        self.assertIn('Start run.bat', text)
        self.assertIn(cz_doctor.BOOT_LINE, text)

    def test_legacy_fooocus_says_to_restart_on_the_branch(self):
        Instance.caps = {'ok': True, 'tool': 'fooocus2026', 'version': '2026.7.0'}
        code, text = self.run_doctor(self.url)
        self.assertEqual(code, 1)
        self.assertIn('custom-26 endpoints only', text)
        self.assertIn('answers as fooocus2026', text)

    def test_another_crispz_app_is_named(self):
        Instance.caps = {'ok': True, 'tool': 'crispz-studio', 'version': '1.0'}
        code, text = self.run_doctor(self.url)
        self.assertEqual(code, 1)
        self.assertIn('crispz-studio', text)
        self.assertIn('another crispz app', text)

    def test_no_endpoint_is_told_apart_from_down(self):
        Instance.caps = None
        code, text = self.run_doctor(self.url)
        self.assertEqual(code, 1)
        self.assertIn('no cli_caps endpoint', text)

    def test_a_crispz_sdxl_instance_passes_when_the_rest_is_fine(self):
        Instance.caps = {'ok': True, 'tool': 'crispz-sdxl', 'version': '0.1.0',
                         'engine': {'tool': 'fooocus2026', 'version': '2026.7.0', 'fake': False},
                         'ops': ['caps', 'gen', 'edit', 'faces'], 'models': ['a.safetensors'], 'loras': [],
                         'hidden': {'checkpoints': {'sd': 3}}, 'model_loaded': True, 'model_switch': False,
                         'supports': {'faces': True}}
        with mock.patch.object(cz_doctor, '_git', side_effect=lambda *a: 'wip/crispz-sdxl' if 'HEAD' in a and
                               '--abbrev-ref' in a else 'abc1234'), \
                mock.patch.object(cz_doctor, '_module_version', return_value='1.0'), \
                mock.patch.object(cz_doctor, 'numpy_ok', return_value=(True, '1.26.4')), \
                mock.patch.object(cz_doctor, 'torch_fits_gpu', return_value=('ok', 'RTX 5090 (sm_120) with torch 2.7.1')):
            code, text = self.run_doctor(self.url)
        self.assertEqual(code, 0, text)
        self.assertIn('crispz-sdxl 0.1.0 on fooocus2026 2026.7.0', text)
        self.assertIn('1 SDXL checkpoints', text)
        self.assertIn('All good', text)

    def test_wrong_branch_is_a_problem(self):
        Instance.caps = {'ok': True, 'tool': 'crispz-sdxl', 'version': '0.1.0', 'engine': {},
                         'supports': {'faces': True}}
        with mock.patch.object(cz_doctor, '_git', return_value='main'), \
                mock.patch.object(cz_doctor, '_module_version', return_value='1.0'):
            code, text = self.run_doctor(self.url)
        self.assertEqual(code, 1)
        self.assertIn('git checkout wip/crispz-sdxl', text)


class TestEnvironmentChecks(unittest.TestCase):
    def test_numpy_2_is_a_problem_with_the_fix_spelled_out(self):
        with mock.patch.object(cz_doctor, 'numpy_ok', return_value=(False, '2.2.6')):
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {'CRISPZ_FAKE_ENGINE': '0'}):
                code = cz_doctor.main('http://127.0.0.1:9', buf)
        self.assertEqual(code, 1)
        self.assertIn('numpy==1.26.4', buf.getvalue())

    def test_a_torch_without_the_gpu_arch_is_a_problem(self):
        detail = ('NVIDIA GeForce RTX 5090 is sm_120; torch 2.1.0+cu121 only has sm_50, sm_90. Needed: '
                  + cz_doctor.BLACKWELL_TORCH)
        with mock.patch.object(cz_doctor, 'torch_fits_gpu', return_value=('arch_mismatch', detail)):
            buf = io.StringIO()
            code = cz_doctor.main('http://127.0.0.1:9', buf)
            self.assertEqual(cz_doctor.main_cli(['--torch-check']), 1)
        self.assertEqual(code, 1)
        self.assertIn('cannot run on this GPU', buf.getvalue())
        self.assertIn('cu128', buf.getvalue())
        with mock.patch.object(cz_doctor, 'torch_fits_gpu', return_value=('no_torch', 'torch is not installed')):
            self.assertEqual(cz_doctor.main_cli(['--torch-check']), 0)

    def test_torch_state_prints_one_word(self):
        with mock.patch.object(cz_doctor, 'torch_fits_gpu', return_value=('arch_mismatch', 'detail')):
            with mock.patch('sys.stdout', new_callable=io.StringIO) as out:
                self.assertEqual(cz_doctor.main_cli(['--torch-state']), 0)
        self.assertEqual(out.getvalue().strip(), 'arch_mismatch')

    def test_torch_recommend_without_torch_is_the_fooocus_pin(self):
        with mock.patch.dict(sys.modules, {'torch': None}):
            self.assertEqual(cz_doctor.recommended_torch(), cz_doctor.DEFAULT_TORCH)
        fake_torch = mock.Mock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.get_device_capability.return_value = (12, 0)
        with mock.patch.dict(sys.modules, {'torch': fake_torch}):
            self.assertEqual(cz_doctor.recommended_torch(), cz_doctor.BLACKWELL_TORCH)
            with mock.patch('sys.stdout', new_callable=io.StringIO) as out:
                cz_doctor.main_cli(['--torch-recommend'])
            self.assertIn('cu128', out.getvalue())

    def test_numpy_check_cli(self):
        with mock.patch.object(cz_doctor, 'numpy_ok', return_value=(True, '1.26.4')):
            self.assertEqual(cz_doctor.main_cli(['--numpy-check']), 0)
        with mock.patch.object(cz_doctor, 'numpy_ok', return_value=(False, '2.2.6')):
            self.assertEqual(cz_doctor.main_cli(['--numpy-check']), 1)

    def test_real_numpy_here_is_reported(self):
        ok, version = cz_doctor.numpy_ok()
        self.assertTrue(version[0].isdigit())
        state, detail = cz_doctor.torch_fits_gpu()
        self.assertIn(state, ('ok', 'no_cuda', 'arch_mismatch', 'no_torch'))


class TestConfigReport(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='czcfg_')
        self.path = os.path.join(self.dir, 'config.txt')

    def write(self, text):
        with open(self.path, 'w', encoding='utf-8') as f:
            f.write(text)

    def test_invalid_json_gives_the_position_and_the_usual_causes(self):
        self.write('{"path_checkpoints": ["D:\\Github\\x"],}')
        lines, problems = cz_doctor.config_report(self.path)
        self.assertIn('INVALID JSON', lines[0])
        self.assertEqual(len(problems), 1)
        self.assertIn('comma after the last entry', problems[0])

    def test_missing_and_present_model_folders_are_listed_one_by_one(self):
        present = os.path.join(self.dir, 'SDXL')
        os.makedirs(present)
        for name in ('a.safetensors', 'b.ckpt', 'readme.txt'):
            open(os.path.join(present, name), 'w').close()
        missing = os.path.join(self.dir, 'nope')
        self.write(json.dumps({'path_checkpoints': [present, missing], 'path_loras': present}))
        lines, problems = cz_doctor.config_report(self.path)
        text = '\n'.join(lines)
        self.assertIn('(2 model files)', text)
        self.assertIn('MISSING', text)
        self.assertEqual(len(problems), 1)
        self.assertIn('path_checkpoints: 1 folder(s) do not exist', problems[0])
        self.assertIn('SDXL and SD 1.5', text)

    def test_no_config_is_not_a_problem(self):
        lines, problems = cz_doctor.config_report(os.path.join(self.dir, 'absent.txt'))
        self.assertEqual(problems, [])
        self.assertIn('none at', lines[0])

    def test_the_report_carries_config_problems(self):
        self.write('{"crispz": {"_comment": "x", "tag": "xl"}, "path_loras": ["Z:\\nowhere"]}')
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {'CRISPZ_CONFIG': self.path, 'CRISPZ_FAKE_ENGINE': '0'}), \
                mock.patch.object(cz_doctor, 'numpy_ok', return_value=(True, '1.26.4')), \
                mock.patch.object(cz_doctor, 'torch_fits_gpu', return_value=('ok', 'gpu')):
            cz_doctor.main('http://127.0.0.1:9', buf)
        out = buf.getvalue()
        self.assertIn('path_loras: 1 folder(s) do not exist', out)
        self.assertIn('tag xl', out)
        self.assertNotIn('_comment', out)


if __name__ == '__main__':
    unittest.main()
