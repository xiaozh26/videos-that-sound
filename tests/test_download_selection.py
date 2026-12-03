"""Speech users can fetch Wan without downloading the unused Auffusion model."""
import hashlib
import json
from types import SimpleNamespace

from scripts import download_models


def test_wan_only_download_keeps_auffusion_out_and_checks_source(tmp_path, monkeypatch):
    import huggingface_hub
    payload = b'pinned test weights'; revision = 'a'*40
    record = {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
    models = {name: {'repo': name, 'revision': revision, 'files': {'weights.bin': record},
                     'manifest_name': 'provenance.json'} for name in ('wan22_ti2v5b', 'auffusion')}
    lock = {'models': models, 'wan_source': {'revision': revision, 'directory': 'third_party/Wan2.2', 'url': 'https://example.invalid/wan'}}
    (tmp_path/'models.lock.json').write_text(json.dumps(lock))
    (tmp_path/'third_party/Wan2.2').mkdir(parents=True)
    monkeypatch.setattr(download_models, 'ROOT', tmp_path)
    calls = []
    def fetch(**kwargs):
        calls.append(kwargs)
        assert kwargs['repo_id'] == 'wan22_ti2v5b'
        path = kwargs['local_dir']; path.mkdir(parents=True)
        (path/'weights.bin').write_bytes(payload)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', fetch)
    monkeypatch.setattr(download_models.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout=revision))
    monkeypatch.setattr(download_models.subprocess, 'check_output', lambda *a, **k: revision+'\n')
    download_models.download('wan')
    assert len(calls) == 1 and not (tmp_path/'models/auffusion').exists()
    assert json.loads((tmp_path/'models/wan22_ti2v5b/provenance.json').read_text())['files'] == {'weights.bin': record}
    download_models.download('wan')
    assert len(calls) == 1  # Verified cached weights are reused without network.
