from modules.logger import log
from .teacache_flux import teacache_flux_forward
from .teacache_hidream import teacache_hidream_forward
from .teacache_lumina2 import teacache_lumina2_forward
from .teacache_ltx import teacache_ltx_forward
from .teacache_mochi import teacache_mochi_forward
from .teacache_cogvideox import teacache_cog_forward
from .teacache_chroma import teacache_chroma_forward


supported_models = ['Flux', 'Chroma', 'CogVideoX', 'Mochi', 'LTX', 'HiDream', 'Lumina2']


def apply_teacache(p):
    from modules import shared
    if not shared.opts.teacache_enabled:
        return
    if not any(shared.sd_model.__class__.__name__.startswith(x) for x in supported_models):
        return
    if not hasattr(shared.sd_model, 'transformer'):
        return
    cls = shared.sd_model.transformer.__class__
    config = (shared.opts.teacache_thresh > 0, p.steps, shared.opts.teacache_thresh)
    changed = getattr(cls, '_torch_tweak_teacache_config', None) != config
    cls.enable_teacache = shared.opts.teacache_thresh > 0
    cls.cnt = 0
    cls.num_steps = p.steps
    cls.rel_l1_thresh = shared.opts.teacache_thresh # 0.25 for 1.5x speedup, 0.4 for 1.8x speedup, 0.6 for 2.0x speedup, 0.8 for 2.25x speedup
    cls.accumulated_rel_l1_distance = 0
    cls.previous_modulated_input = None
    cls.previous_residual = None
    if shared.sd_model.__class__.__name__.startswith('HiDream'):
        cls.ret_steps = p.steps * 0.1
    if shared.sd_model.__class__.__name__.startswith('Lumina2'):
        cls.cache = {}
        cls.uncond_seq_len = None
    if changed:
        cls._torch_tweak_teacache_config = config
        shared.model_revision += 1
    log.info(f'Transformers cache: type=teacache cls={shared.sd_model.__class__.__name__} thresh={shared.opts.teacache_thresh}')
