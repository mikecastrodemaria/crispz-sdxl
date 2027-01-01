"""crispz-sdxl: SD 1.5 next to SDXL. caps list both architectures, the pipeline
applies the SD 1.5 rules (no refs, no refiner, no fast performance, SD 1.5 size,
LoRAs of the other architecture dropped), all with warnings. Crafted safetensors
headers stand for the models; the fake engine renders. The real engine path is
measured on the CPU bench (FORK.md), not here.

Run:  python -m pytest tests/test_cz_arch.py -q
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.argv = sys.argv[:1]

import cz_imageio  # noqa: E402
import cz_models  # noqa: E402
import cz_protocol  # noqa: E402
import modules.config as cfg  # noqa: E402

XL_KEYS = ['model.diffusion_model.input_blocks.0.0.weight', 'model.diffusion_model.label_emb.0.0.weight']
SD_KEYS = ['model.diffusion_model.input_blocks.0.0.weight']
XL_LORA = ['lora_unet_input_blocks_4_1_transformer_blocks_1_attn1_to_k.lora_down.weight']
SD_LORA = ['lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_k.lora_down.weight']


def safetensors(folder, name, keys):
    header = json.dumps({k: {'dtype': 'F16', 'shape': [1], 'data_offsets': [0, 2]} for k in keys}).encode()
    with open(os.path.join(folder, name), 'wb') as f:
        f.write(struct.pack('<Q', len(header)) + header + b'\0\0' * len(keys))
    return name


class ArchCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='czarch_')
        self.ckpt = os.path.join(self.dir, 'ckpt')
        self.lora = os.path.join(self.dir, 'lora')
        os.makedirs(self.ckpt)
        os.makedirs(self.lora)
        models = [safetensors(self.ckpt, 'juggernautXL.safetensors', XL_KEYS),
                  safetensors(self.ckpt, 'epicrealism_sd15.safetensors', SD_KEYS),
                  safetensors(self.ckpt, 'svd.safetensors', ['model.diffusion_model.time_stack.0.weight'])]
        loras = [safetensors(self.lora, 'ink_xl.safetensors', XL_LORA), safetensors(self.lora, 'ink_sd15.safetensors', SD_LORA)]
        self.patches = [
            mock.patch.dict(os.environ, {'CRISPZ_FAKE_ENGINE': '1', 'CRISPZ_OUT_DIR': os.path.join(self.dir, 'out'),
                                         'CRISPZ_CONFIG': os.path.join(self.dir, 'none.txt')}),
            mock.patch.multiple(cfg, model_filenames=models, lora_filenames=loras, paths_checkpoints=[self.ckpt],
                                paths_loras=[self.lora], default_base_model_name='juggernautXL.safetensors',
                                default_aspect_ratio='1152*896'),
            mock.patch.object(cz_models, '_cache_path', return_value=os.path.join(self.dir, 'cache.json')),
        ]
        for p in self.patches:
            p.start()
        self.src = os.path.join(self.dir, 'in.png')
        Image.new('RGB', (64, 64), (1, 2, 3)).save(self.src)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def gen(self, **spec):
        return json.loads(cz_protocol.cli_gen(json.dumps(dict({'protocol': 1, 'prompt': 'a cat', 'seed': 1}, **spec))))


class TestCaps(ArchCase):
    def test_caps_list_both_architectures_and_name_the_sd15_files(self):
        caps = json.loads(cz_protocol.cli_caps('{}'))
        self.assertEqual(caps['models'], ['juggernautXL.safetensors', 'epicrealism_sd15.safetensors'])
        self.assertEqual(caps['sd15'], {'models': ['epicrealism_sd15.safetensors'], 'loras': ['ink_sd15.safetensors']})
        self.assertEqual(caps['hidden'], {'checkpoints': {'svd': 1}})
        self.assertEqual(caps['archs'], ['sdxl', 'sd15'])
        self.assertFalse(caps['supports_by_arch']['sd15']['refs'])
        self.assertTrue(caps['supports_by_arch']['sdxl']['refs'])
        self.assertIn('512x768', caps['options']['aspect_ratios_sd15'])

    def test_the_sdxl_only_view_still_exists(self):
        models, loras, report = cz_models.sdxl_lists(list(cfg.model_filenames), list(cfg.lora_filenames),
                                                     [self.ckpt], [self.lora])
        self.assertEqual((models, loras), (['juggernautXL.safetensors'], ['ink_xl.safetensors']))
        self.assertEqual(report['checkpoints'], {'svd': 1, 'sd': 1})


class TestSd15Rules(ArchCase):
    def test_an_sd15_model_drops_refs_refiner_fast_mode_and_picks_an_sd15_size(self):
        res = self.gen(model='epicrealism', refs=[self.src], refiner='juggernaut', performance='Lightning',
                       loras=['ink_xl:0.8', 'ink_sd15:0.6'])
        self.assertTrue(res['ok'], res)
        self.assertEqual(res['arch'], 'sd15')
        text = ' | '.join(res['warnings'])
        for expected in ('1 ref(s) ignored', 'refiner ignored', 'Lightning needs an SDXL LoRA', '768x512 for SD 1.5',
                         'LoRA ink_xl.safetensors is SDXL'):
            self.assertIn(expected, text)
        self.assertEqual((res['refs_used'], res['loras']), (0, ['ink_sd15.safetensors:0.6']))
        meta = cz_imageio.read_meta(res['images'][0])
        self.assertEqual((meta['width'], meta['height'], meta['performance'], meta['model'], meta['arch']),
                         (768, 512, 'Speed', 'epicrealism_sd15.safetensors', 'sd15'))
        self.assertIn('_sd15_seed1_768x512', os.path.basename(res['images'][0]))

    def test_an_explicit_size_is_kept_for_sd15(self):
        res = self.gen(model='epicrealism', width=512, height=640)
        self.assertEqual(cz_imageio.read_meta(res['images'][0])['height'], 640)
        self.assertFalse(any('for SD 1.5' in w for w in res['warnings']))

    def test_an_sdxl_model_keeps_everything_but_the_sd15_lora(self):
        res = self.gen(refs=[self.src], loras=['ink_xl:0.8', 'ink_sd15:0.6'], width=1024, height=1024)
        self.assertEqual((res['arch'], res['refs_used'], res['loras']), ('sdxl', 1, ['ink_xl.safetensors:0.8']))
        self.assertTrue(any('ink_sd15.safetensors is SD15' in w for w in res['warnings']))

    def test_the_default_model_decides_on_the_remote_route(self):
        with mock.patch.object(cz_protocol, 'ROUTE', 'remote'), \
                mock.patch.object(cfg, 'default_base_model_name', 'epicrealism_sd15.safetensors'):
            res = self.gen(model='juggernaut', refs=[self.src])
        self.assertEqual(res['arch'], 'sd15')
        self.assertTrue(any('refused on the remote route' in w for w in res['warnings']))
        self.assertTrue(any('ref(s) ignored' in w for w in res['warnings']))

    def test_edit_on_sd15_keeps_the_input_and_drops_the_refs(self):
        res = json.loads(cz_protocol.cli_edit(json.dumps({'protocol': 1, 'op': 'edit', 'prompt': 'night', 'seed': 1,
                                                          'model': 'epicrealism', 'input': self.src, 'refs': [self.src]})))
        self.assertTrue(res['ok'], res)
        self.assertEqual((res['arch'], res['edit_mode'], res['refs_used']), ('sd15', 'img2img', 0))

    def test_arch_helpers(self):
        self.assertEqual(cz_models.arch_of_checkpoint('epicrealism_sd15.safetensors'), 'sd15')
        self.assertEqual(cz_models.arch_of_checkpoint('juggernautXL.safetensors'), 'sdxl')
        self.assertEqual(cz_models.arch_of_checkpoint('missing.safetensors'), 'unknown')
        self.assertEqual(cz_models.arch_of_lora('ink_sd15.safetensors'), 'sd15')
        self.assertEqual(cfg.checkpoint_arch('epicrealism_sd15.safetensors'), 'sd')


class TestEngineErrorReason(unittest.TestCase):
    def test_the_reason_of_a_failed_task_reaches_the_client(self):
        import cz_pipeline

        class Task:
            results = []
            last_error = 'HTTPError: HTTP Error 429: Too Many Requests'
        with self.assertRaises(cz_pipeline.ProtocolError) as cm:
            cz_pipeline._collect_images(Task())
        self.assertIn('the engine failed: HTTPError: HTTP Error 429', str(cm.exception))
        Task.last_error = None
        with self.assertRaises(cz_pipeline.ProtocolError) as cm:
            cz_pipeline._collect_images(Task())
        self.assertIn('no image file was produced', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
