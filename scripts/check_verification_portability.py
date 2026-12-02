#!/usr/bin/env python3
"""Small CPU checks for the packaged verifiers; no model files or GPU needed.

Run with the repository environment:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/check_verification_portability.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from scripts import verify_joint_continuation as joint
from scripts import verify_wan_native_latent as native
from scripts.decode_gray_time_hq_frames import _difference
from scripts.verification_paths import repository_path, selected_cuda_device


class VerificationPortabilityTests(unittest.TestCase):
    def setUp(self):
        cache = REPO_ROOT/'.cache'
        cache.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='verifier-check-', dir=cache)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def test_paths_use_checkout_root_instead_of_current_directory(self):
        elsewhere = self.root/'elsewhere'
        elsewhere.mkdir()
        original = Path.cwd()
        try:
            os.chdir(elsewhere)
            self.assertEqual(repository_path('outputs/new.json', root=self.root),
                             self.root/'outputs/new.json')
        finally:
            os.chdir(original)
        self.assertEqual(repository_path(self.root/'outputs/new.json', root=self.root),
                         self.root/'outputs/new.json')

    def test_paths_reject_parent_and_symlink_escapes(self):
        for value in ('../outside.json', self.root.parent/'outside.json'):
            with self.assertRaises(ValueError):
                repository_path(value, root=self.root)
        (self.root/'outside-link').symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            repository_path('outside-link/other.json', root=self.root)
        with self.assertRaises(FileNotFoundError):
            repository_path('missing.json', root=self.root, must_exist=True)

    def test_metadata_root_is_the_clone_for_release_relative_paths(self):
        sequence = self.root/'outputs/continuation/native'
        source = self.root/'outputs/source/native'
        sequence.mkdir(parents=True)
        source.mkdir(parents=True)
        data = {'schema_version': 1, 'source_frames_used': 125,
                'continuation_rgb_frames': 129, 'lineage': joint.EXPECTED_LINEAGE}
        for key, path in {
            'source_manifest': source/'manifest.json',
            'source_native_rgb': source/'terminal_native_rgb.npy',
            'source_terminal_latent': source/'final_latent.npy',
            'anchor_rgb': sequence/'anchor_rgb.npy',
            'anchor_latent': sequence/'anchor_latent.npy',
            'continuation_latent': sequence/'continuation_latent.npy',
        }.items():
            path.write_bytes(b'path validation only')
            data[key] = str(path.relative_to(self.root))
            data[key+'_sha256'] = 'a'*64
        path = sequence/'continuation_provenance.json'
        path.write_text(json.dumps(data))
        with patch.object(joint, 'ROOT', self.root):
            _, resolved, root, _ = joint.load_lineage(sequence)
            self.assertEqual(root, self.root)
            self.assertEqual(resolved['source_manifest'], source/'manifest.json')
            data['source_manifest'] = '../outside.json'
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                joint.load_lineage(sequence)

    def test_single_device_selection_has_no_host_specific_allowlist(self):
        for value in ('0', '8', 'GPU-abcd-1234', 'MIG-GPU-abcd-1234/1/0'):
            self.assertEqual(selected_cuda_device({'CUDA_VISIBLE_DEVICES': value}), value)
        for value in ('', '-1', '0,1', ' 0 ', 'all', 'GPU-', None):
            with self.assertRaises(ValueError):
                selected_cuda_device({'CUDA_VISIBLE_DEVICES': value})

    def test_existing_lineage_and_native_shape_contracts(self):
        self.assertTrue(joint.cpu_self_test()['passed'])
        latent = np.zeros((48, 2, 2, 4), dtype=np.float32)
        self.assertEqual(native.validate_native_latent(latent), (5, 32, 64, 3))
        with self.assertRaises(ValueError):
            native.validate_native_latent(latent.astype(np.float64))

    def test_copied_audio_comparison_preserves_exact_and_numeric_results(self):
        original = np.array([.25, -.5], dtype=np.float32)
        exact = _difference(original, original.copy())
        self.assertTrue(exact['bitexact'])
        self.assertEqual(exact['max_abs_error'], 0.)
        changed = _difference(original, np.array([.5, -.5], dtype=np.float32))
        self.assertFalse(changed['bitexact'])
        self.assertEqual(changed['max_abs_error'], .25)
        self.assertFalse(_difference(original, original[:1])['shape_equal'])

    def test_cli_help_imports_this_checkout_from_another_working_directory(self):
        # A foreign PYTHONPATH package would fail immediately if bootstrap order
        # accidentally depended on the old outer project or the caller's cwd.
        foreign = self.root/'foreign'
        (foreign/'videosthatsound').mkdir(parents=True)
        (foreign/'videosthatsound/__init__.py').write_text(
            "raise RuntimeError('Imported foreign project package')\n")
        env = {**os.environ, 'PYTHONPATH': str(foreign), 'CUDA_VISIBLE_DEVICES': '',
               'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        for name in ('verify_wan_native_latent.py', 'verify_joint_continuation.py',
                     'decode_gray_time_hq_frames.py'):
            completed = subprocess.run([sys.executable, str(REPO_ROOT/'scripts'/name), '--help'],
                                       cwd=foreign, env=env, text=True, capture_output=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn('--sequence', completed.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
