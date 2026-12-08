"""Torch Tweak model compile backend for Intel GPUs.

Torch Tweak tunes every new input shape of a module on its first call: it measures XPU graphs, Torch Inductor,
OpenVINO and eager on that shape and keeps the fastest backend that beats eager by the configured margin. SD.Next
requires a 4% speedup over eager before selecting a non-eager backend, to avoid choosing XPU graphs for marginal
gains. Later calls with the shape run the selected backend.
The selection is saved under the Torch Tweak cache directory, keyed by the weights, so a restart skips tuning.

A Torch Tweak build that tracks parameters drops the tuned shapes of a component when a parameter is written in place
through the tensor API, moved or replaced, since it compares the address and version counter of every parameter on
each call. A write through `.data`, a changed attribute or a patched forward, such as FreeU, HiDiffusion or a PEFT
adapter scale, is not seen by that check; the owner bumps `shared.model_revision` and Torch Tweak drops the tuned
shapes. `reset_torch_tweak` remains for a manual reset. Backends serve the weights and the forward they were built on.
"""

import functools
import weakref
import torch
from modules.logger import log


TORCH_TWEAK_MIN_SPEEDUP = 1.04
_states = weakref.WeakSet()


class _ClassForward(torch.nn.Module):
    """Calls the forward of the module's class, bypassing the patched forward of the instance."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return type(self.module).forward(self.module, *args, **kwargs)


class TorchTweakState:
    """Serves the calls of one module through Torch Tweak once every weight of the module is on the XPU.

    Calls before that, and calls while offloading moved weights away, run the module unchanged.
    Torch Tweak compares the parameters itself, and reads `shared.model_revision`, so either signal drops the tuned shapes.
    """

    def __init__(self, module: torch.nn.Module, name: str):
        self.module = module
        self.name = name
        self.tuned = None
        self.on_device = False

    def reset(self, reason: str | None = None):
        if self.tuned is not None:
            mark_dirty = getattr(self.tuned, "mark_dirty", None)
            if reason is not None and callable(mark_dirty):
                mark_dirty(reason)
            else:
                self.tuned.reset()
        self.on_device = False

    def _weights_on_xpu(self) -> bool:
        stack = [self.module]
        seen = set()
        found = False
        while stack:
            module = stack.pop()
            if id(module) in seen:
                continue
            seen.add(id(module))
            for tensor in module._parameters.values(): # pylint: disable=protected-access
                if tensor is not None:
                    found = True
                    if tensor.device.type != "xpu":
                        return False
            for tensor in module._buffers.values(): # pylint: disable=protected-access
                if tensor is not None:
                    found = True
                    if tensor.device.type != "xpu":
                        return False
            stack.extend(module._modules.values()) # pylint: disable=protected-access
        return found

    def __call__(self, original_forward, *args, **kwargs):
        if not self._weights_on_xpu():
            if self.on_device:
                log.debug(f"Model compile: task=torch-tweak component={self.name} weights left the device")
                self.reset()
            return original_forward(*args, **kwargs)
        if self.tuned is None:
            from modules import shared
            from torch_tweak.torch import OnlineTunedModule
            self.tuned = OnlineTunedModule(
                _ClassForward(self.module),
                name=self.name,
                min_speedup=TORCH_TWEAK_MIN_SPEEDUP,
                revision=lambda: shared.model_revision,
            )
            log.info(f"Model compile: task=torch-tweak component={self.name}")
        self.on_device = True
        return self.tuned(*args, **kwargs)


def tweak_module(module, name: str):
    """Serves the forward of `module` through Torch Tweak in place and returns `module`.

    Accelerate offload hooks move the weights in the forward of the instance and call `_old_forward` after that,
    so the hooked forward stays outside.
    """
    if not isinstance(module, torch.nn.Module):
        log.warning(f"Model compile: task=torch-tweak component={name} skipped: not a module")
        return module
    if "_torch_tweak" in module.__dict__:
        return module
    state = TorchTweakState(module, name)
    attribute = "_old_forward" if "_old_forward" in module.__dict__ else "forward"
    original_forward = getattr(module, attribute)

    @functools.wraps(original_forward)
    def forward(*args, **kwargs):
        return state(original_forward, *args, **kwargs)

    setattr(module, attribute, forward)
    module._torch_tweak = state # pylint: disable=protected-access
    _states.add(state)
    return module


def _keep_bfloat16_vae(vae):
    from modules import shared
    if getattr(vae, "dtype", None) != torch.bfloat16 or not getattr(vae.config, "force_upcast", False):
        return
    if shared.opts.diffusers_vae_upcast == 'true':
        return
    # The float32 upcast before every decode replaces the weights, and the decoder would be tuned again for every image.
    # bfloat16 has the exponent range of float32, so the upcast does not prevent the overflow it exists for.
    vae.register_to_config(force_upcast=False)
    log.info('Model compile: task=torch-tweak vae dtype=bfloat16 upcast=False')


def _vae_skip_tweak(vae) -> bool:
    from modules import shared
    _keep_bfloat16_vae(vae)
    if getattr(vae, "dtype", None) not in (torch.float16, torch.bfloat16):
        return False
    if getattr(vae.config, "force_upcast", False) or shared.opts.no_half_vae:
        log.warning('Model compile: task=torch-tweak vae=skipped: upcast replaces the decoder weights every decode')
        return True
    return False


def torch_tweak_available() -> bool:
    try:
        import torch_tweak.torch
    except Exception as e:
        log.warning(f'Model compile: task=torch-tweak not installed: {e}. Install with: pip install "torch-tweak>=0.6.0"')
        return False
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        log.warning('Model compile: task=torch-tweak requires an Intel GPU')
        return False
    return True


def compile_torch_tweak(sd_model, options, apply_to_components: bool, offload_mode: str):
    if not torch_tweak_available():
        return sd_model
    if offload_mode != 'none':
        # Each move of the weights rebuilds the tuned backends, which costs more than the backends save.
        log.warning(f'Model compile: task=torch-tweak skipped: offload={offload_mode} moves the weights between images. Set model offload mode to none and reload the model, for a model that fits in VRAM')
        return sd_model
    prefix = f"sdnext-{sd_model.__class__.__name__}"
    if not apply_to_components:
        if hasattr(sd_model, "decoder") and hasattr(sd_model, "encoder"):
            if _vae_skip_tweak(sd_model):
                return sd_model
            tweak_module(sd_model.decoder, f"{prefix}-decoder")
            tweak_module(sd_model.encoder, f"{prefix}-encoder")
            return sd_model
        return tweak_module(sd_model, prefix)

    from modules.sd_models_utils import apply_function_to_model
    if "VAE" in options and getattr(sd_model, "vae", None) is not None:
        if _vae_skip_tweak(sd_model.vae):
            options = [opt for opt in options if opt != "VAE"]
    return apply_function_to_model(sd_model, lambda model, op=None, sd_model=None: tweak_module(model, f"{prefix}-{op}"), options, op="compile")


def reset_torch_tweak(reason: str | None = None):
    """Drops the tuned backends of every module manually, for example from a test.

    A weight change that Torch Tweak cannot see should bump `shared.model_revision` instead, so the changing code
    does not need to import this module. With a reason, a Torch Tweak that supports `mark_dirty` logs why.
    """
    for state in list(_states):
        state.reset(reason)
