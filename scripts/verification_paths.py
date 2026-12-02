"""Portable path and device validation shared by independent verifiers."""
import os
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
PORTABILITY_NOTE = (
    'Portable release adaptation of the original project verifier. '
    'Archived verification reports retain their original script hashes; '
    'packaging the verifier does not rerun or replace those reports.'
)


def repository_path(value, *, root=REPO_ROOT, must_exist=False):
    """Resolve relative metadata/CLI paths against the checkout, not the cwd."""
    root = Path(root).resolve()
    path = Path(value)
    path = (root/path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(root):
        raise ValueError('Keep verification inputs and outputs inside this checkout.')
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def selected_cuda_device(environ=None):
    """Require one explicitly selected device; never choose a machine's GPU."""
    value = (os.environ if environ is None else environ).get('CUDA_VISIBLE_DEVICES', '')
    if not isinstance(value, str) or not re.fullmatch(
            r'(?:0|[1-9][0-9]*|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)', value):
        raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly one available GPU index or UUID.')
    return value
