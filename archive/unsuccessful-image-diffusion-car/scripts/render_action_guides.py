"""Depth-only complete vehicle actions seen by one fixed camera.

Reuses the project meshes and perspective z-buffer. No image appearance or audio
is rendered. Unlike the older long controls, neither camera nor crop tracks the
vehicle; screen displacement and perspective growth must survive into the demo.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from videosthatsound import ROOT
from scripts.render_geometry_guides import train,racing_car,rotation,transform,box,raster_depth


def cubic(points,u):
    a,b,c,d=np.asarray(points,float)
    p=(1-u)**3*a+3*(1-u)**2*u*b+3*(1-u)*u*u*c+u**3*d
    v=3*(1-u)**2*(b-a)+6*(1-u)*u*(c-b)+3*u*u*(d-c)
    return p,v


CAR_POINTS=[(-6,0,-10),(-6,0,-1),(-1,0,2),(5.4,0,2)]
TRAIN_START=np.array([-19.,0.,-15.]);TRAIN_END=np.array([1.,0.,1.])


def inverse_pose(parts,matrix,position):
    return [((vertices-np.asarray(position))@matrix,faces) for vertices,faces in parts]


def geometry(scene,u,duration):
    if scene=='steam_train':
        position=TRAIN_START+(TRAIN_END-TRAIN_START)*u
        direction=TRAIN_END-TRAIN_START
        distance=float(np.linalg.norm(direction))*u
        t=distance/6
        theta=-.12+.24*t;old_position=(25*np.sin(theta),0,25*(1-np.cos(theta)))
        # train(): first29 pieces are locomotive, then5 smoke puffs, then108
        # curved rail pieces. Replace those old rails with the new straight path.
        local=inverse_pose(train(t)[:34],rotation('y',-theta),old_position)
        # Compress the old very tall plume so approach framing keeps both smoke
        # and wheels visible. This changes geometry only.
        local=[(v,f) if i<29 else (v*np.array([1.,.55,1.])+np.array([0.,1.17,0.]),f) for i,(v,f) in enumerate(local)]
        heading=-np.arctan2(direction[2],direction[0]);orient=rotation('y',heading)
        moving=[(*transform(part,orient,position),True) for part in local]
        normal=np.array([-direction[2],0,direction[0]])/np.linalg.norm(direction)
        fixed=[]
        for side in [-1,1]:
            center=(TRAIN_START+TRAIN_END)/2+normal*side*.9+np.array([0,-1.5,0])
            fixed.append((*transform(box((0,0,0),(np.linalg.norm(direction)+12,.12,.12)),orient,center),False))
        # A few ties provide stationary ground references, without entering the
        # foreground mask used for visual/acoustic weighting.
        for f in np.linspace(-.2,1.3,21):
            center=TRAIN_START+direction*f+np.array([0,-1.61,0])
            fixed.append((*transform(box((0,0,0),(.18,.12,2.6)),orient,center),False))
        camera=np.array([12.,8.,18.]);target=np.array([-2.,-.3,-3.]);ground=-1.7
    else:
        position,direction=cubic(CAR_POINTS,u)
        samples=np.linspace(0,u,max(2,int(u*160)+2));points=np.stack([cubic(CAR_POINTS,s)[0] for s in samples])
        distance=np.linalg.norm(np.diff(points,axis=0),axis=1).sum();scale=1.2;t=distance/(6*scale)
        old_matrix=rotation('y',-.45+.9*t)@rotation('x',.06*np.sin(np.pi*t))
        old_position=(-2.8+5.6*t,0,1.4*np.sin(np.pi*t))
        local=[(v*scale,f) for v,f in inverse_pose(racing_car(t,False,True),old_matrix,old_position)]
        position=position+np.array([0.,.17,0.])
        heading=-np.arctan2(direction[2],direction[0]);orient=rotation('y',heading)
        moving=[(*transform(part,orient,position),True) for part in local]
        fixed=[]
        # Low curb segments trace the turn and remain fixed to reveal parallax.
        for side in [-1,1]:
            for a,b in zip(np.linspace(0,1,22)[:-1],np.linspace(0,1,22)[1:]):
                pa,va=cubic(CAR_POINTS,a);pb,_=cubic(CAR_POINTS,b)
                normal=np.array([-va[2],0,va[0]])/np.linalg.norm(va)
                center=(pa+pb)/2+normal*side*2.0+np.array([0,-.85,0])
                angle=-np.arctan2((pb-pa)[2],(pb-pa)[0])
                fixed.append((*transform(box((0,0,0),(np.linalg.norm(pb-pa),.10,.10)),rotation('y',angle),center),False))
        camera=np.array([0.,4.5,16.]);target=np.array([1.5,0.,-4.]);ground=-.85
    return moving+fixed,camera,target,ground,position


def mask_metrics(mask):
    ys,xs=np.where(mask>.5)
    if not len(xs):raise ValueError('Subject vanished from the fixed camera')
    return {'centroid_xy':[float(xs.mean()),float(ys.mean())],
            'bbox_xyxy':[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())],
            'bbox_area_pixels':int((xs.max()-xs.min()+1)*(ys.max()-ys.min()+1)),
            'foreground_area_pixels':int(len(xs)),
            'touches_border':bool(xs.min()==0 or xs.max()==mask.shape[1]-1 or ys.min()==0 or ys.max()==mask.shape[0]-1)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',choices=['steam_train','racing_car'],required=True)
    p.add_argument('--frames',type=int,default=64);p.add_argument('--duration-seconds',type=float,default=10.24)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if not args.out.resolve().is_relative_to(ROOT):p.error('Keep output inside project')
    if args.out.exists():p.error('Choose a new output directory')
    if args.frames<2 or not 0<args.duration_seconds<=20:p.error('Invalid frame count or duration')
    args.out.mkdir(parents=True);depths=[];masks=[];rows=[]
    for k,u in enumerate(np.linspace(0,1,args.frames)):
        objects,camera,target,ground,position=geometry(args.scene,u,args.duration_seconds)
        depth,mask=raster_depth(objects,camera,target,512,256,ground=ground,return_mask=True)
        depths.append(depth);masks.append(mask);rows.append({'frame':k,'seconds':k*args.duration_seconds/args.frames,'world_position':position.tolist(),**mask_metrics(mask)})
    depths=np.stack(depths);masks=np.stack(masks);inverse=np.where(np.isfinite(depths),1/depths,0)
    high=float(np.quantile(inverse[inverse>0],.99));control=np.clip(inverse/high,0,1).astype(np.float32)
    np.save(args.out/'control.npy',control);np.save(args.out/'foreground.npy',masks);np.save(args.out/'metric_depth.npy',depths)
    for k,frame in enumerate(control):Image.fromarray(np.rint(frame*255).astype(np.uint8)).save(args.out/f'{k:04d}.png')
    sheet=Image.new('RGB',(1024,840),'#eee');draw=ImageDraw.Draw(sheet)
    for j,k in enumerate(np.linspace(0,args.frames-1,6,dtype=int)):
        x=j%2*512;y=j//2*280;sheet.paste(Image.open(args.out/f'{k:04d}.png'),(x,y+24));draw.text((x+6,y+5),f'{rows[k]["seconds"]:.2f}s, frame {k}',fill='black')
    sheet.save(args.out/'contact-sheet.jpg',quality=95)
    centroids=np.array([r['centroid_xy'] for r in rows]);areas=np.array([r['bbox_area_pixels'] for r in rows])
    stats={'first_last_centroid_distance_pixels':float(np.linalg.norm(centroids[-1]-centroids[0])),
        'centroid_x_range_pixels':float(np.ptp(centroids[:,0])),'centroid_y_range_pixels':float(np.ptp(centroids[:,1])),
        'first_last_bbox_area_ratio':float(areas[-1]/areas[0]),'max_min_bbox_area_ratio':float(areas.max()/areas.min()),
        'clipped_frames':sum(r['touches_border'] for r in rows),'frames':rows}
    (args.out/'motion-metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
    manifest={'scene':args.scene,'frames':args.frames,'duration_seconds':args.duration_seconds,'native_fps':args.frames/args.duration_seconds,
        'purpose':'depth conditioning only; no final image appearance or audio','camera':camera.tolist(),'target':target.tolist(),
        'camera_motion':'fixed throughout; no tracking, image translation or post-render cropping','temporal_normalization':'fixed inverse depth',
        'motion':'far-to-near approach on stationary rails with rolling wheel spokes and rising smoke' if args.scene=='steam_train' else 'approach around a bend followed by foreground lateral pass, tangent-aligned body and rolling wheel spokes',
        'limitations':'Depth-only shape constraints do not guarantee diffusion preserves anatomy, wheel rotation, or exact sound synchronization.',
        'summary_metrics':{k:v for k,v in stats.items() if k!='frames'}}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(args.scene,manifest['summary_metrics'],flush=True)


if __name__=='__main__':main()
