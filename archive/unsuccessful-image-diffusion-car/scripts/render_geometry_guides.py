"""Render depth-only 3D animation controls; these are NOT final video frames.

Perspective projection, a z-buffer, rigid transforms, banking flight, a curved
rail trajectory, rolling wheel spokes, and rising smoke provide geometric cues.
All generated appearance and acoustic content remain the diffusion model's job.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from videosthatsound import ROOT


def ellipsoid(center,radii,nu=16,nv=10):
    u=np.linspace(0,2*np.pi,nu,endpoint=False);v=np.linspace(0,np.pi,nv)
    vertices=np.array([[np.sin(b)*np.cos(a),np.cos(b),np.sin(b)*np.sin(a)] for b in v for a in u])
    faces=[]
    for j in range(nv-1):
        for i in range(nu):
            a=j*nu+i;b=j*nu+(i+1)%nu;c=(j+1)*nu+i;d=(j+1)*nu+(i+1)%nu
            faces.extend([[a,b,c],[b,d,c]])
    return vertices*np.array(radii)+np.array(center),np.array(faces)


def box(center,size):
    vertices=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]],float)
    faces=np.array([[0,1,2],[1,3,2],[4,6,5],[5,6,7],[0,4,1],[1,4,5],
                    [2,3,6],[3,7,6],[0,2,4],[2,6,4],[1,5,3],[3,5,7]])
    return vertices*np.array(size)/2+center,faces


def rotation(axis,angle):
    c,s=np.cos(angle),np.sin(angle)
    if axis=='x':return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    if axis=='y':return np.array([[c,0,s],[0,1,0],[-s,0,c]])
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def transform(mesh,matrix,position=(0,0,0)):
    v,f=mesh;return v@matrix.T+position,f


def airplane(t,continuous=False):
    parts=[ellipsoid((0,0,0),(4.1,.48,.48)),
        ellipsoid((-.1,-.64,-1.9),(1.,.32,.32)),ellipsoid((-.1,-.64,1.9),(1.,.32,.32))]
    for sign in [-1,1]:
        for points in [[(1.,0,sign*.3),(-1.3,-.05,sign*5.3),(-2.,-.05,sign*5.1),(-.7,0,sign*.3)],
                       [(-2.6,.15,sign*.2),(-3.5,.22,sign*2.1),(-4.,.22,sign*1.9),(-3.6,.15,sign*.2)]]:
            parts.append((np.array(points),np.array([[0,1,2],[0,2,3]])))
    parts.append((np.array([[-2.7,.2,0],[-3.6,2.0,0],[-4.,1.9,0],[-3.8,.2,0]]),np.array([[0,1,2],[0,2,3]])))
    # Rigid rotation changes perspective and reveals different surfaces.
    orientation=rotation('y',-.3+.6*t)@rotation('z',.08+.12*t)@rotation('x',-.22+.44*t)
    if continuous:orientation=rotation('y',-.3+.35*np.sin(.9*t))@rotation('z',.12)@rotation('x',-.22+.35*np.sin(1.2*t))
    position=np.array([-2.2+4.4*t,2.+1.4*t,0.8*np.sin(t*np.pi)])
    return [transform(p,orientation,position) for p in parts]


def train(t):
    parts=[box((-.2,0,0),(7.,.65,1.8)),ellipsoid((.8,.75,0),(2.6,.85,.85)),
           box((-2.4,1.,0),(1.8,2.2,2.0)),box((-2.4,2.2,0),(2.1,.22,2.3)),
           box((2.3,1.8,0),(.55,1.1,.55))]
    traveled=6*t
    for x in [-2.4,-.3,1.8]:
        for side in [-1,1]:
            center=np.array([x,-.72,side*.95])
            parts.append(ellipsoid(center,(.72,.72,.18)))
            for angle in [0,np.pi/3,2*np.pi/3]:
                spoke=box((0,0,0),(1.32,.09,.07))
                parts.append(transform(spoke,rotation('z',angle-traveled/.72),center+np.array([0,0,side*.18])))
    theta=-.12+.24*t;rad=25
    orientation=rotation('y',-theta)
    position=np.array([rad*np.sin(theta),0,rad*(1-np.cos(theta))])
    objects=[transform(p,orientation,position) for p in parts]
    for i in range(5):
        age=(t*2+i*.7)%3.5
        center=orientation@np.array([2.3-age*.6,2.6+age*.9,0])+position
        objects.append(ellipsoid(center,(.3+age*.28,.3+age*.26,.3+age*.25)))
    # Rails follow the same circular path as the train body.
    for a,b in zip(np.linspace(-.8,.8,55)[:-1],np.linspace(-.8,.8,55)[1:]):
        angle=(a+b)/2
        for side in [-1,1]:
            radius=rad+side*.9
            center=(radius*np.sin(angle),-1.5,rad-radius*np.cos(angle))
            objects.append(transform(box((0,0,0),(radius*(b-a),.12,.12)),rotation('y',-angle),center))
    return objects


def racing_car(t,continuous=False,sport_profile=False):
    parts=[box((0,0,0),(3.8,.65,1.75)),ellipsoid((-.35,.55,0),(1.25,.65,.8)),
           box((1.6,-.05,0),(.8,.35,1.85)),box((-1.8,.45,0),(.25,.12,2.0))]
    if sport_profile:
        # A low trapezoidal cabin gives a sloping windshield instead of the
        # original oversized oval dome. Keep wheelbase and motion unchanged.
        vertices=np.array([[-1.05,.3,-.7],[.85,.3,-.7],[.85,.3,.7],[-1.05,.3,.7],
                           [-.65,.8,-.55],[.15,.8,-.55],[.15,.8,.55],[-.65,.8,.55]])
        faces=np.array([[0,1,4],[1,5,4],[1,2,5],[2,6,5],[2,3,6],[3,7,6],[3,0,7],[0,4,7],[4,5,6],[4,6,7]])
        parts[1]=(vertices,faces)
    for x in [-1.3,1.3]:
        for side in [-1,1]:
            center=np.array([x,-.37,side*.88]);parts.append(ellipsoid(center,(.46,.46,.18)))
            for angle in [0,np.pi/2]:parts.append(transform(box((0,0,0),(.8,.07,.06)),rotation('z',angle-6*t/.46),center+np.array([0,0,side*.18])))
    matrix=rotation('y',-.45+.9*t)@rotation('x',.06*np.sin(np.pi*t))
    if continuous:matrix=rotation('y',-.25+.35*np.sin(t))@rotation('x',.06*np.sin(np.pi*t))
    return [transform(p,matrix,(-2.8+5.6*t,0,1.4*np.sin(np.pi*t))) for p in parts]


def rocket(t):
    parts=[ellipsoid((0,2.4,0),(.55,3.,.55)),box((0,-.3,0),(.85,.6,.85))]
    for angle in [0,np.pi/2,np.pi,3*np.pi/2]:
        fin=(np.array([[.4,1.,0],[1.2,-.65,0],[.35,-.45,0]]),np.array([[0,1,2]]))
        parts.append(transform(fin,rotation('y',angle)))
    matrix=rotation('z',.035*np.sin(np.pi*t));position=(0,5*t,0)
    objects=[transform(p,matrix,position) for p in parts]
    # Irregular overlapping puffs form a plume rather than seven isolated balls.
    rng=np.random.default_rng(180)
    for i in range(32):
        a=rng.uniform(0,2*np.pi);radius=rng.uniform(0,1)*(.6+2*t)
        rise=rng.uniform(0,.8)+.35*t
        scale=rng.uniform(.25,.65)*(1+.45*t)
        objects.append(ellipsoid((radius*np.cos(a),-.55+rise,radius*np.sin(a)),(scale,scale*.8,scale),nu=10,nv=7))
    # Thin, tapering exhaust stays attached to the climbing rocket.
    for i in range(10):
        u=i/9;y=-.45+(5*t-.1)*u;radius=.18+.35*(1-u)
        objects.append(ellipsoid((.08*np.sin(i*2+t*8),y,0),(radius,.35+abs(5*t)/14,radius),nu=10,nv=7))
    return objects


def helicopter(t):
    parts=[ellipsoid((0,1,0),(1.7,.8,.75)),ellipsoid((-2.5,1.1,0),(1.65,.18,.18)),
           box((0,2,0),(.15,.65,.15)),
           box((-.2,-.05,-.9),(3.2,.12,.12)),box((-.2,-.05,.9),(3.2,.12,.12))]
    for side in [-1,1]:parts.append(box((.25,.3,side*.7),(.12,.7,.12)))
    for angle in [0,np.pi/2]:
        parts.append(transform(box((0,0,0),(6.8,.045,.16)),rotation('y',angle+6*np.pi*t),(0,2.36,0)))
        parts.append(transform(box((0,0,0),(1.05,.07,.06)),rotation('z',angle+10*np.pi*t),(-3.9,1.5,.25)))
    parts.append((np.array([[-3.5,1,0],[-4.,2.1,0],[-4.2,1,0]]),np.array([[0,1,2]])))
    matrix=rotation('y',-.35+.7*t)@rotation('x',.12*np.sin(2*np.pi*t))
    position=(2*np.sin(np.pi*(t-.5)),.5+.25*np.sin(2*np.pi*t),.5*np.cos(2*np.pi*t))
    return [transform(p,matrix,position) for p in parts]


def bell(t):
    # A surface of revolution with a flared lip, suspended from a fixed yoke.
    profile=[(.25,1.4),(.48,1.3),(.65,.9),(.75,.2),(1.,-.45),(1.35,-.65),(1.35,-.8),(1.15,-.85)]
    vertices=np.array([[r*np.cos(a),y,r*np.sin(a)] for r,y in profile for a in np.linspace(0,2*np.pi,32,endpoint=False)])
    faces=[]
    for j in range(len(profile)-1):
        for i in range(32):
            a=j*32+i;b=j*32+(i+1)%32;c=a+32;d=b+32;faces.extend([[a,b,c],[b,d,c]])
    swing=.55*np.sin(4*np.pi*t)
    pivot=np.array([0,1.7,0]);matrix=rotation('z',swing)
    shell=transform((vertices-pivot,np.array(faces)),matrix,pivot)
    parts=[shell,box((0,2.,0),(3.7,.35,.4))]
    for x in [-1.8,1.8]:parts.append(box((x,.3,0),(.28,3.7,.4)))
    clapper=[box((0,.5,0),(.13,1.7,.13)),ellipsoid((0,-.4,0),(.22,.22,.22))]
    parts += [transform((v-pivot,f),rotation('z',-.35*np.sin(4*np.pi*t-.4)),pivot) for v,f in clapper]
    return parts


def pendulum_clock(t):
    parts=[box((0,.4,0),(2.7,5.,.55)),ellipsoid((0,1.7,.45),(1.08,1.08,.13))]
    for angle,length in [(np.pi/5,.65),(-np.pi/2,.85)]:
        parts.append(transform(box((0,length/2,0),(.07,length,.08)),rotation('z',angle),(0,1.7,.62)))
    pivot=np.array([0,.7,.65]);angle=.35*np.sin(8*np.pi*t)
    parts.append(transform(box((0,-1.1,0),(.09,2.2,.08)),rotation('z',angle),pivot))
    parts.append(transform(ellipsoid((0,-2.2,0),(.4,.4,.13)),rotation('z',angle),pivot))
    return parts


def drum(t):
    parts=[ellipsoid((0,0,0),(1.55,.72,1.55)),ellipsoid((0,.7,0),(1.56,.055,1.56))]
    for angle in np.linspace(0,2*np.pi,10,endpoint=False):
        parts.append(box((1.5*np.cos(angle),0,1.5*np.sin(angle)),(.1,1.3,.1)))
    for side in [-1,1]:
        # Alternating sticks rotate around a grip; tips strike the membrane.
        phase=8*np.pi*t+(0 if side==1 else np.pi)
        lift=-.22+.65*(.5+.5*np.cos(phase))
        parts.append(transform(box((0,0,-1.),(.09,.09,2.5)),rotation('x',lift),(side*.5,1.2,1.55)))
    for x,z in [(-1.,-.5),(1.,-.5),(0,1.)]:parts.append(box((x,-1.25,z),(.12,1.5,.12)))
    return parts


def motorcycle(t,continuous=False):
    parts=[ellipsoid((0,.25,0),(.8,.45,.4)),box((-.4,.65,0),(1.4,.16,.65)),
           box((.9,.7,0),(.13,1.8,.13)),box((.95,1.5,0),(.13,.13,1.2))]
    for x in [-1.2,1.2]:
        parts.append(ellipsoid((x,-.5,0),(.65,.65,.22)))
        for a in np.linspace(0,np.pi,5,endpoint=False):
            parts.append(transform(box((0,0,0),(1.15,.05,.06)),rotation('z',a-8*t),(x,-.5,.24)))
    # Helmet, torso, bent thighs and forearms give an articulated rider silhouette.
    parts += [ellipsoid((-.05,2.05,0),(.35,.4,.35)),ellipsoid((-.35,1.35,0),(.45,.65,.35))]
    for side in [-1,1]:
        parts.append(transform(box((0,0,0),(.85,.22,.2)),rotation('z',-.45),(.35,1.45,side*.38)))
        parts.append(transform(box((0,0,0),(.8,.28,.28)),rotation('z',-.5),(-.05,.55,side*.5)))
    matrix=rotation('y',-.4+.8*t)@rotation('x',.18*np.sin(np.pi*t))
    if continuous:matrix=rotation('y',-.3+.4*np.sin(t))@rotation('x',.18*np.sin(np.pi*t))
    return [transform(p,matrix,(-1.5+3*t,0,.5*np.sin(np.pi*t))) for p in parts]


def raster_depth(objects,camera,target,width,height,ground=None,return_mask=False):
    forward=np.array(target)-camera;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right)
    up=np.cross(right,forward);basis=np.stack([right,up,forward])
    depth=np.full((height,width),np.inf,np.float32);focal=width*.95
    foreground=np.zeros((height,width),np.float32)
    if ground is not None:
        # Ray/plane intersection avoids clipping a huge ground triangle when
        # its vertices extend behind the camera's near plane.
        x,y=np.meshgrid((np.arange(width)+.5-width/2)/focal,(height/2-np.arange(height)-.5)/focal)
        ray_y=x*right[1]+y*up[1]+forward[1]
        distance=(ground-camera[1])/np.where(abs(ray_y)>1e-8,ray_y,1e-8)
        depth=np.where(distance>.1,distance,np.inf).astype(np.float32)
    for item in objects:
        vertices,faces=item[:2];is_foreground=item[2] if len(item)>2 else True
        points=(vertices-camera)@basis.T
        xy=np.c_[width/2+focal*points[:,0]/points[:,2],height/2-focal*points[:,1]/points[:,2]]
        for face in faces:
            z=points[face,2]
            if np.any(z<=.1):continue
            triangle=xy[face];lo=np.maximum(np.floor(triangle.min(0)).astype(int),0)
            hi=np.minimum(np.ceil(triangle.max(0)).astype(int),[width-1,height-1])
            if np.any(hi<lo):continue
            x,y=np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5)
            a,b,c=triangle
            denom=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
            if abs(denom)<1e-8:continue
            wa=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/denom
            wb=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/denom;wc=1-wa-wb
            inside=(wa>=0)&(wb>=0)&(wc>=0)
            # Perspective-correct inverse-depth interpolation.
            inverse=wa/z[0]+wb/z[1]+wc/z[2]
            values=np.where(inside,1/np.maximum(inverse,1e-8),np.inf)
            view=depth[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            mask=foreground[lo[1]:hi[1]+1,lo[0]:hi[0]+1];mask[values<view]=float(is_foreground)
            np.minimum(view,values,out=view)
    return (depth,foreground) if return_mask else depth


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',choices=['airplane','steam_train','racing_car','rocket_launch','helicopter','church_bell','pendulum_clock','snare_drum','motorcycle','dog_running','tiger_running','student_walking'],required=True)
    p.add_argument('--frames',type=int,default=25);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--duration-seconds',type=float,default=4.)
    p.add_argument('--sport-profile',action='store_true',help='Use the revised low sports-car cabin')
    p.add_argument('--tracking-fraction',type=float,default=1.,help='Fraction of object translation followed by the camera; 1 preserves the original tracking rig')
    p.add_argument('--camera-distance-scale',type=float,default=1.);args=p.parse_args()
    if not .5<=args.camera_distance_scale<=2:p.error('Camera scale must be between .5 and 2')
    if not 0<=args.tracking_fraction<=1:p.error('Tracking fraction must be between zero and one')
    if args.frames<2 or not 0<args.duration_seconds<=20:p.error('Require >=2 frames and duration in (0,20]')
    if not args.out.resolve().is_relative_to(ROOT):p.error('Keep guides inside project')
    args.out.mkdir(parents=True,exist_ok=True)
    values=[];foreground=[]
    continuous=args.duration_seconds>4
    for seconds in np.arange(args.frames)*args.duration_seconds/args.frames:
        t=seconds/4
        tracking=np.zeros(3)
        if args.scene=='airplane':
            objects=airplane(t,continuous);camera=np.array([11.,7.,17.]);target=(0,2.8,0);ground=-2.5
            if continuous:tracking=np.array([4.4*t,1.4*t,0.])
        elif args.scene=='steam_train':
            objects=train(t);camera=np.array([12.,7.,18.]);target=(0,1,0);ground=-1.7
            if continuous:
                theta=-.12+.24*t;tracking=np.array([25*(np.sin(theta)-np.sin(-.12)),0,25*(np.cos(-.12)-np.cos(theta))])
        elif args.scene=='racing_car':
            objects=racing_car(t,continuous,args.sport_profile);camera=np.array([8.,4.,12.]);target=(0,0,0);ground=-.85
            if continuous:tracking=np.array([5.6*t,0.,0.])
        elif args.scene=='rocket_launch':
            objects=rocket(t);camera=np.array([13.,8.+2*t,18.]);target=(0,3.+2*t,0);ground=-1.1
            if continuous:tracking=np.array([0.,3*t,0.])
        elif args.scene=='helicopter':
            objects=helicopter(t);camera=np.array([9.,6.,14.]);target=(0,1.5,0);ground=-1.2
        elif args.scene=='church_bell':
            objects=bell(t);camera=np.array([4.,2.,9.]);target=(0,.5,0);ground=-2.
        elif args.scene=='pendulum_clock':
            objects=pendulum_clock(t);camera=np.array([2.,1.,10.]);target=(0,.3,0);ground=-2.3
        elif args.scene=='snare_drum':
            objects=drum(t);camera=np.array([4.,4.,7.]);target=(0,.3,0);ground=-2.
        elif args.scene in {'dog_running','tiger_running','student_walking'}:
            from scripts.living_geometry import quadruped,student
            if args.scene=='student_walking':
                objects,tracking=student(seconds,ellipsoid,transform,rotation)
                camera=np.array([4.1,2.6,7.7]);target=(0,1.25,0)
            else:
                objects,tracking=quadruped(seconds,args.scene,ellipsoid,transform,rotation)
                camera=np.array([4.2,2.7,8.6]);target=(0,1.,0)
            ground=0.
        else:
            objects=motorcycle(t,continuous);camera=np.array([7.,4.,11.]);target=(0,.5,0);ground=-1.2
            if continuous:tracking=np.array([3*t,0.,0.])
        tracking=tracking*args.tracking_fraction
        camera+=tracking;target=np.array(target)+tracking
        camera=np.array(target)+(camera-np.array(target))*args.camera_distance_scale
        depth,mask=raster_depth(objects,camera,target,512,256,ground=ground,return_mask=True)
        values.append(depth);foreground.append(mask)
    depths=np.stack(values);np.save(args.out/'metric_depth.npy',depths)
    np.save(args.out/'foreground.npy',np.stack(foreground))
    # Fixed inverse-depth normalization across the WHOLE animation, no flicker.
    inverse=np.where(np.isfinite(depths),1/depths,0)
    high=float(np.quantile(inverse[inverse>0],.99));images=np.clip(inverse/high,0,1)
    np.save(args.out/'control.npy',images.astype(np.float32))
    sheet=Image.new('RGB',(1024,3*280),'white');draw=ImageDraw.Draw(sheet)
    for i,frame in enumerate(images):Image.fromarray(np.rint(frame*255).astype(np.uint8)).save(args.out/f'{i:04d}.png')
    for j,i in enumerate(np.linspace(0,args.frames-1,6,dtype=int)):
        x=j%2*512;y=j//2*280;sheet.paste(Image.open(args.out/f'{i:04d}.png'),(x,y+24));draw.text((x+5,y+5),f'3D depth guide, frame {i}',fill='black')
    sheet.save(args.out/'contact-sheet.jpg')
    (args.out/'manifest.json').write_text(json.dumps({'scene':args.scene,'frames':args.frames,'purpose':'depth conditioning only, not final image or audio',
        'renderer':'perspective triangle rasterizer with z-buffer','temporal_normalization':'fixed inverse depth','camera_distance_scale':args.camera_distance_scale,
        'duration_seconds':args.duration_seconds,'native_fps':args.frames/args.duration_seconds,'sport_profile':args.sport_profile,
        'tracking_fraction':args.tracking_fraction,
        'camera_motion':f'camera follows {args.tracking_fraction:g} of the authored tracking displacement; remaining object translation stays visible',
        'long_motion':'continuous physical time with recorded camera tracking fraction; no repeated frame sequence' if continuous else None,
        'motion':{'airplane':'banking, climbing rigid airplane','steam_train':'curved rail path, rigid locomotive, rolling spokes, rising smoke',
            'racing_car':'turning rigid car, rolling wheel spokes','rocket_launch':'vertical ascent, variable exhaust and expanding smoke',
            'helicopter':'hovering, banking, changing heading, rotating main and tail rotor blades',
            'church_bell':'swinging bell and counter-swinging clapper',
            'pendulum_clock':'rigid clock case and oscillating pendulum',
            'snare_drum':'alternating rotating drumsticks striking a fixed drum',
            'motorcycle':'turning, leaning motorcycle with rolling spokes and rider silhouette',
            'dog_running':'articulated diagonal running gait, stance/swing foot paths, two-link leg IK, body bob, flexible tail, periodic jaw opening',
            'tiger_running':'articulated quadruped running gait, stance/swing foot paths, two-link leg IK, body bob, flexible long tail',
            'student_walking':'alternating leg IK with stance foot planting, body bob, counter-swinging arms, backpack and tracking camera'}[args.scene]},indent=2)+'\n')
    if args.scene in {'dog_running','tiger_running','student_walking'}:
        from scripts.living_geometry import LIMITATIONS
        path=args.out/'manifest.json';metadata=json.loads(path.read_text())
        metadata.update(motion_limitations=LIMITATIONS[args.scene],appearance_source='none; geometry-only conditioning',ground_contact='stance offsets cancel forward translation; curved heading is approximate')
        path.write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':main()
