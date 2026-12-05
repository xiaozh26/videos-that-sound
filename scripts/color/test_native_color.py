"""CPU checks for exact color quantization and unchanged grayscale readout."""
import itertools
import unittest
import numpy as np
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""

from scripts.color.export_native_color import quantize_native_color, exact_gray16


def test_color_png_readout_matches_gray_without_other_inputs(tmp_path, monkeypatch):
    import cv2
    import torch
    import soundfile as sf
    from scripts.color import export_native_color as color
    from videosthatsound import gray_time_hq as gray

    monkeypatch.setattr(color, 'ROOT', tmp_path)
    monkeypatch.setattr(gray, 'ROOT', tmp_path)
    rng = np.random.default_rng(104)
    layout = gray.HQGrayLayout(frames=4, width=32)
    source = tmp_path/'color'
    baseline = tmp_path/'gray'
    for folder in (source, baseline):
        (folder/'frames').mkdir(parents=True)
        # If accidentally used for reconstruction, these cannot decode.
        (folder/'audio.wav').write_bytes(b'not synthesis input')
        (folder/'manifest.json').write_text('not synthesis input')
    color.write_json(source/'timeline.json', {'schema': color.SCHEMA,
        'color_reduction': color.COLOR_RULE, 'reconstructed_grayscale_layout': layout.metadata(),
        'audio_reconstruction': gray.POLICY})
    color.write_json(baseline/'timeline.json', {'schema': gray.SCHEMA,
        'layout': layout.metadata(), 'audio_reconstruction': gray.POLICY})
    for i in range(layout.frames):
        native = rng.uniform(.1,.9,(512,32,3))
        gray16 = np.rint(native.mean(-1)*65535).astype(np.uint16)
        rgb16 = color.quantize_native_color(native,gray16)
        assert cv2.imwrite(str(source/'frames'/f'{i:04d}.png'),rgb16[...,::-1])
        assert cv2.imwrite(str(baseline/'frames'/f'{i:04d}.png'),np.repeat(gray16[...,None],3,-1))
    _, spectrum, mel, _ = color.read_color_spectrum(source)
    _, original, original_mel, _, _ = gray.load_hq_spectrogram(baseline)
    np.testing.assert_array_equal(spectrum, original)
    np.testing.assert_array_equal(mel.numpy(), original_mel.numpy())
    class ProbeVocoder:
        calls = 0
        def __call__(self, value):
            self.calls += 1
            return torch.tanh(value.mean(1)/20).repeat_interleave(160,-1)[:,None]
    a, b = ProbeVocoder(), ProbeVocoder()
    color.decode_color(source,tmp_path/'decoded',vocoder=a)
    gray_audio = gray.decode_hq_audio(baseline,vocoder=b)
    actual,_ = sf.read(tmp_path/'decoded/audio_raw.wav',dtype='float32')
    np.testing.assert_array_equal(actual,gray_audio['raw'])
    assert a.calls == b.calls == 1


def test_schema_and_nonintegral_means_are_rejected(tmp_path):
    import cv2
    import pytest
    from scripts.color import export_native_color as color
    from videosthatsound.gray_time_hq import HQGrayLayout, POLICY
    (tmp_path/'frames').mkdir()
    timeline={'schema':color.SCHEMA,'color_reduction':color.COLOR_RULE,
              'reconstructed_grayscale_layout':HQGrayLayout(frames=1,width=16).metadata(),
              'audio_reconstruction':POLICY}
    color.write_json(tmp_path/'timeline.json',timeline)
    rgb=np.zeros((512,16,3),np.uint16);rgb[0,0,0]=1
    cv2.imwrite(str(tmp_path/'frames/0000.png'),rgb)
    with pytest.raises(ValueError,match='representable'):
        color.read_color_spectrum(tmp_path)
    timeline['schema']='wrong';color.write_json(tmp_path/'timeline.json',timeline)
    with pytest.raises(ValueError,match='Unknown color'):
        color.read_color_spectrum(tmp_path)


def test_reference_is_opened_only_after_frame_decode(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts.color import decode_lossless as decode
    from scripts.color import export_native_color as color
    from videosthatsound.gray_time_hq import HQGrayLayout, POLICY
    events=[]
    monkeypatch.setattr(color,'ROOT',tmp_path)
    monkeypatch.setattr(decode,'output_path',lambda p:Path(p))
    from pathlib import Path
    timeline=tmp_path/'timeline.json'
    color.write_json(timeline,{'schema':color.SCHEMA,'color_reduction':color.COLOR_RULE,
        'reconstructed_grayscale_layout':HQGrayLayout(frames=1,width=16).metadata(),
        'audio_reconstruction':POLICY})
    video=tmp_path/'video.mkv';video.write_bytes(b'fixture')
    def command(args, **kwargs):
        if args[0]=='ffprobe':
            return json.dumps({'streams':[{'codec_type':'video','codec_name':'ffv1','pix_fmt':'gbrp16le','height':512,'width':16},
                {'codec_type':'audio','codec_name':'pcm_f32le','sample_rate':'16000'}]}).encode()
        events.append('read-reference')
        assert 'decode-frames' in events
        return np.zeros(640,dtype='<f4').tobytes()
    def extract(args,**kwargs):
        assert '-an' in args
        Path(args[-1].replace('%04d','0000')).write_bytes(b'fixture')
        return SimpleNamespace(returncode=0)
    def synth(sequence,out):
        events.append('decode-frames');out.mkdir()
        import soundfile as sf
        for name in ('audio_raw.wav','audio_float.wav'):
            sf.write(out/name,np.zeros(640,np.float32),16000,subtype='FLOAT')
    monkeypatch.setattr(decode.subprocess,'check_output',command)
    monkeypatch.setattr(decode.subprocess,'run',extract)
    monkeypatch.setattr(decode,'read_canonical_pixels',lambda p:np.zeros((512,16,3),np.uint16))
    monkeypatch.setattr(decode,'decode_frames',synth)
    report=decode.decode_lossless(video,timeline,tmp_path/'out',compare_archive_audio=True,make_preview=False)
    assert events==['decode-frames','read-reference']
    assert report['waveform_bitexact'] and report['reference_read_after_reconstruction']


def test_speech_color_uses_matching_readout_and_deterministic_hop_trim(tmp_path, monkeypatch):
    import cv2
    import torch
    import soundfile as sf
    from scripts.color import export_native_color_speech as color
    from videosthatsound import speech_gray_hq as gray
    from videosthatsound.speech_gray import SpeechGrayLayout
    monkeypatch.setattr(color,'ROOT',tmp_path)
    monkeypatch.setattr(gray,'ROOT',tmp_path)
    monkeypatch.setattr(gray,'vocoder_signature',color.vocoder_signature)
    layout=SpeechGrayLayout(frames=4,width=64)
    source,baseline=tmp_path/'color',tmp_path/'gray'
    for folder in (source,baseline):
        (folder/'frames').mkdir(parents=True)
        (folder/'audio.wav').write_bytes(b'not a decoder input')
        (folder/'config.json').write_text('not a decoder input')
    color.write_json(source/'timeline.json',{'schema':color.SCHEMA,
        'color_reduction':color.COLOR_RULE,'reconstructed_grayscale_layout':layout.metadata(),
        'audio_reconstruction':color.POLICY,'vocoder':color.vocoder_signature()})
    color.write_json(baseline/'timeline.json',{'schema':gray.SCHEMA,'layout':layout.metadata(),
        'audio_reconstruction':gray.POLICY,'vocoder':color.vocoder_signature()})
    rng=np.random.default_rng(337)
    for i in range(layout.frames):
        native=rng.uniform(.2,.8,(512,64,3))
        target=np.rint(native.mean(-1)*65535).astype(np.uint16)
        pixels=quantize_native_color(native,target)
        assert cv2.imwrite(str(source/'frames'/f'{i:04d}.png'),pixels[...,::-1])
        assert cv2.imwrite(str(baseline/'frames'/f'{i:04d}.png'),np.repeat(target[...,None],3,-1))
    _,spectrum,mel,_=color.read_speech_color_spectrum(source)
    _,expected,expected_mel,_,_=gray.load_speech_spectrum(baseline)
    assert spectrum.shape==(80,layout.target_cols)
    np.testing.assert_array_equal(spectrum,expected)
    np.testing.assert_array_equal(mel.numpy(),expected_mel.numpy())
    class SpeechProbe:
        def __call__(self,value):
            return torch.tanh(value.mean(1)/20).repeat_interleave(256,-1)[:,None]
    monkeypatch.setattr(color,'load_color_speech_vocoder',SpeechProbe)
    _,_,report=color.decode_speech_color(source,tmp_path/'decoded')
    expected_audio=gray.decode_speech_audio(baseline,vocoder=SpeechProbe())
    actual,rate=sf.read(tmp_path/'decoded/audio_raw.wav',dtype='float32')
    np.testing.assert_array_equal(actual,expected_audio['raw'])
    assert rate==22050 and len(actual)==layout.audio_samples
    assert report['tail_samples_removed']==layout.target_cols*256-layout.audio_samples


class ColorQuantizationTests(unittest.TestCase):
    def test_random_and_gamut_extremes(self):
        rng = np.random.default_rng(24)
        color = rng.random((19, 23, 3))
        color[0, :8] = np.array(list(itertools.product([0., 1.], repeat=3)))
        target = np.rint(color.mean(-1) * 65535).astype(np.uint16)
        pixels = quantize_native_color(color, target)
        np.testing.assert_array_equal(exact_gray16(pixels), target)
        self.assertLessEqual(float(np.abs(pixels / 65535 - color).max()), 1.5 / 65535)

    def test_grayscale_is_unchanged(self):
        values = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        color = np.repeat((values.astype(np.float64) / 65535)[..., None], 3, -1)
        pixels = quantize_native_color(color, values)
        np.testing.assert_array_equal(pixels, np.repeat(values[..., None], 3, -1))

    def test_target_must_be_native_mean(self):
        with self.assertRaises(ValueError):
            quantize_native_color(np.full((2, 2, 3), .5), np.zeros((2, 2), np.uint16))

    def test_integer_divisibility_is_checked(self):
        with self.assertRaises(ValueError):
            exact_gray16(np.array([[[1, 0, 0]]], dtype=np.uint16))

    def test_rounding_minimizes_squared_rgb_error(self):
        rng = np.random.default_rng(47)
        rgb = rng.random((30, 1, 3))
        targets = np.rint(rgb.mean(-1) * 65535).astype(np.uint16)
        pixels = quantize_native_color(rgb, targets)
        for original, chosen, mean in zip(rgb[:, 0], pixels[:, 0], targets[:, 0]):
            ideal = original * 65535
            center = np.rint(ideal).astype(int)
            cost = np.square(chosen.astype(float) - ideal).sum()
            for offset in itertools.product(range(-2, 3), repeat=3):
                candidate = center + offset
                if candidate.min() >= 0 and candidate.max() <= 65535 and candidate.sum() == 3 * int(mean):
                    self.assertLessEqual(cost, np.square(candidate - ideal).sum() + 1e-9)


if __name__ == '__main__':
    unittest.main()
