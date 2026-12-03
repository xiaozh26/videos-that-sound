#!/usr/bin/env python3
"""Build a focused review with joint and three frame-decoded overlay players."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence',type=Path,help='New composer output; omit to build the bundled demo gallery')
    parser.add_argument('--replace',action='store_true')
    args=parser.parse_args()
    folder=(ROOT/args.sequence).resolve() if args.sequence else ROOT/'demos/baselines'
    if not folder.is_relative_to(ROOT):raise ValueError('Keep review outputs inside this checkout')
    out=folder/'index.html'
    if out.exists() and not args.replace:raise FileExistsError(out)
    published=args.sequence is None
    report=json.loads((folder/('provenance.json' if published else 'comparison.json')).read_text())
    cfg=json.loads((ROOT/'scripts/baselines/configs/train-independent-v1.json').read_text())
    links=[]
    def href(path):
        path=path.resolve()
        if not path.is_file() or not path.is_relative_to(ROOT):raise FileNotFoundError(path)
        value=os.path.relpath(path,folder);links.append(value)
        return html.escape(quote(value,safe='/'),quote=True)
    def link(path,label):return f'<a href="{href(path)}">{html.escape(label)}</a>'
    def card(title,video,poster,description,evidence):
        poster_attr=f' poster="{href(poster)}"' if poster else ''
        return f'<article><h2>{html.escape(title)}</h2><video controls preload="metadata" playsinline{poster_attr} src="{href(video)}"></video><p>{html.escape(description)}</p><p class="small">124 frames · 25 fps · 4.96 seconds · {evidence}</p></article>'
    joint=ROOT/'demos/train.mp4' if published else folder/'joint-unchanged/video.mp4'
    cards=[card('Joint generation',joint,ROOT/'demos/train-poster.jpg' if published else None,
        'Video and audio predictions exchange feedback during denoising. The final saved grayscale frames are decoded to reconstruct this soundtrack.',
        link(ROOT/'configs/train.json','Joint configuration'))]
    rows=[]
    for slug in ['025','050','075']:
        alpha=int(slug);item=report['conditions'][f'alpha-{slug}']
        if not all(item['checks'].values()):raise ValueError('Incomplete reconstruction checks')
        video=folder/(f'train-overlay-{slug}.mp4' if published else f'alpha-{slug}/video.mp4')
        if hashlib.sha256(video.read_bytes()).hexdigest()!=item['video_sha256']:raise ValueError('Video hash changed')
        manifest=folder/(f'train-overlay-{slug}-manifest.json' if published else f'alpha-{slug}/manifest.json')
        cards.append(card(f'Terminal overlay · {alpha}% spectrum',video,
            folder/f'train-overlay-{slug}-poster.png' if published else None,
            f'{100-alpha}% independent grayscale video + {alpha}% independent spectrum. After this blend, the resulting PNG pixels are read to produce the soundtrack you hear.',
            link(manifest,'Pixel and audio checks')))
        m=item['metrics'];rows.append(f'<tr><td>{alpha}%</td><td>{m["image_mae_to_independent_video"]:.4f}</td><td>{m["spectrum_rmse_to_independent_audio"]:.4f}</td></tr>')
    guide=link(ROOT/'scripts/baselines/README.md','Reproduce this comparison or decode the released pixels')
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Train: sound decoded from frames</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:white;color:#202124;font:16px/1.55 Arial,sans-serif}}main{{max-width:1240px;margin:40px auto;padding:0 26px}}h1{{font-size:34px;line-height:1.2}}h2{{font-size:21px}}h3{{font-size:16px}}.small{{font-size:13px;color:#666}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:28px}}video{{display:block;width:100%;background:#111;border-radius:4px}}a{{color:#245789}}.flow{{padding:20px 0;margin:22px 0;border-top:1px solid #ddd;border-bottom:1px solid #ddd}}details{{margin-top:24px;border-top:1px solid #ddd;padding-top:16px}}summary{{cursor:pointer}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #ddd}}@media(max-width:760px){{.grid{{grid-template-columns:1fr}}main{{padding:0 18px}}}}</style>
<main><p class="small">EVERY PLAYER USES SOUND RECONSTRUCTED FROM ITS SAVED GRAYSCALE FRAMES</p><h1>Joint generation and a simple spectrum overlay</h1>
<p>For the naive baseline, we generate the video and spectrum independently, blend them once after generation, then decode the resulting grayscale PNGs. All three preset blend strengths are shown.</p>
<p class="flow">Independent Wan video + independent Auffusion spectrum → fixed terminal pixel blend → save grayscale 16-bit PNGs → unchanged PNG-only decoder → soundtrack</p>
<div class="grid">{''.join(cards)}</div><p>The percentage controls the spectrum's contribution to each pixel. More spectrum weight changes both the picture and its decoded sound. These comparisons do not establish one method as best in every respect.</p><p>{guide}</p>
<details><summary>Method, checks and remaining limits</summary><p>The compositor uses <code>(1-alpha)*grayscale(video) + alpha*expanded_spectrum</code>. One fixed global linear interpolation aligns the spectrum with the decoder's sample centers; ordinary 2×2 repetition restores the physical frame size. There is no learned compositor, optimization or additional diffusion step.</p>
<p>Each soundtrack is then reconstructed from actual saved PNGs using the same 2×2 area mean, global FIR/downsampling by 112, original log-mel mapping and HiFiGAN. All seven blend/pixel/audio/container checks passed for each overlay. The independent source uses the same prompt, seeds and 50-step schedule, with all coupling disabled. An additional VAE replay was not performed for that source.</p>
<p>The 25% overlay retains more picture contrast; the 75% overlay washes out more detail. The joint train also has visible bands and brightness changes. Sound identity and fine motion/audio synchronization remain perceptual questions.</p>
<table><tr><th>Spectrum weight</th><th>Image mean absolute change</th><th>Spectrum RMSE</th></tr>{''.join(rows)}</table>
<p>Image change is relative to the independent video, and spectrum error is relative to the independent spectrum before blending. These are transport measurements, not quality rankings. Spectrum-only calibration RMSE is {report['conditions']['alpha-100']['metrics']['spectrum_rmse_to_independent_audio']:.5f}.</p></details>
<details><summary>Exact prompts and settings</summary><h3>Visual prompt</h3><p>{html.escape(cfg['prompt']['image'])}</p><h3>Audio prompt</h3><p>{html.escape(cfg['prompt']['audio'])}</p><h3>Visual negative prompt</h3><p>{html.escape(cfg.get('image_negative','') or 'None')}</p><h3>Audio negative prompt</h3><p>{html.escape(cfg.get('audio_negative','') or 'None')}</p><p>Video seed 42; audio seed 8202; 50 steps; 896×512; 25 fps. Native frames 1–124 and independent spectrum columns 4–499 are retained. {link(ROOT/'scripts/baselines/configs/train-independent-v1.json','Full independent configuration')}.</p></details></main>
<script>const players=[...document.querySelectorAll('video')];for(const p of players)p.addEventListener('play',()=>{{for(const q of players)if(q!==p)q.pause();}});</script></html>'''
    if page.count('<video ')!=4 or 'independent-external-track.mp4' in page:raise AssertionError('Only frame-decoded players belong in this gallery')
    out.write_text(page)
    evidence={'page_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'players':4,
        'links':links,'all_local_links_exist':True,'external_mux_player_present':False,
        'media_regenerated':False,'gpu_used':False}
    (folder/'review-evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({'page':str(out),'links':len(links),'players':4}))


if __name__=='__main__':main()
