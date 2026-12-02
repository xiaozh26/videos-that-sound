"""Disable learned cross-frame motion blocks for a controlled native-frame ablation."""
from diffusers.models.unets.unet_motion_model import AnimateDiffTransformer3D


def attach_temporal_bypass(model,is_disabled):
    def hook(module,args,kwargs,output):
        if not is_disabled():return output
        hidden=kwargs.get('hidden_states',args[0] if args else None)
        if hidden is None:raise ValueError('Temporal block did not expose its input')
        return hidden
    handles=[module.register_forward_hook(hook,with_kwargs=True) for module in model.modules()
             if isinstance(module,AnimateDiffTransformer3D)]
    if not handles:raise ValueError('No motion blocks found for the ablation')
    return handles
