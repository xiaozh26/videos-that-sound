"""Timed language conditioning without changing pretrained network weights."""
import torch
from diffusers.models.transformers.transformer_2d import Transformer2DModel


def schedule_weights(entries,frames,seconds_per_frame,transition_seconds=.64):
    starts=[float(e['start_seconds']) for e in entries]
    if not starts or starts[0]!=0 or any(b<=a for a,b in zip(starts,starts[1:])):
        raise ValueError('Prompt schedule must start at zero and increase strictly')
    if frames<2 or seconds_per_frame<=0 or transition_seconds<0:raise ValueError('Invalid schedule timing')
    if transition_seconds and any(b-a<transition_seconds for a,b in zip(starts,starts[1:])):
        raise ValueError('Prompt transitions may not overlap')
    time=torch.arange(frames,dtype=torch.float32)*seconds_per_frame
    weights=torch.zeros(frames,len(entries))
    index=torch.bucketize(time,torch.tensor(starts[1:]),right=True)
    weights.scatter_(1,index[:,None],1.)
    if transition_seconds:
        for k,start in enumerate(starts[1:],1):
            mix=((time-start)/transition_seconds+.5).clamp(0,1)
            active=(time>=start-transition_seconds/2)&(time<=start+transition_seconds/2)
            weights[active]=0;weights[active,k-1]=1-mix[active];weights[active,k]=mix[active]
    return weights


def attach_frame_text_hooks(model,get_context):
    """Override only spatial cross-attention text after AnimateDiff flattens B,F.

    AnimateDiff's public forward repeats a single text embedding over frames.
    Spatial Transformer2DModel blocks already operate on the flattened frames,
    so their documented encoder_hidden_states input can carry one text per frame.
    Temporal attention and all checkpoint weights remain unchanged.
    """
    def hook(module,args,kwargs):
        context=get_context()
        if context is not None:
            hidden=args[0] if args else kwargs['hidden_states']
            if context.shape[0]!=hidden.shape[0]:raise ValueError('Frame text batch differs from spatial attention batch')
            kwargs={**kwargs,'encoder_hidden_states':context}
        return args,kwargs
    return [m.register_forward_pre_hook(hook,with_kwargs=True) for m in model.modules() if isinstance(m,Transformer2DModel)]
