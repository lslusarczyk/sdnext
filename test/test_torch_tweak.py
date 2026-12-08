import importlib.util
import inspect
import unittest
from unittest.mock import patch

import torch

from modules import shared
from modules.intel import torch_tweak


class FakeOnlineTunedModule:
    def __init__(self, module, name, min_speedup, revision=None):
        self.module = module
        self.name = name
        self.revision = revision
        self.min_speedup = min_speedup
        self.resets = 0
        self.reasons = []

    def __call__(self, *args, **kwargs):
        return "tuned"

    def reset(self):
        self.resets += 1

    def mark_dirty(self, reason):
        self.reasons.append(reason)
        self.reset()


class Component(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, sample, timestep=None, return_dict=True): # pylint: disable=unused-argument
        return self.linear(sample)


TORCH_TWEAK_ON_XPU = importlib.util.find_spec("torch_tweak") is not None and hasattr(torch, "xpu") and torch.xpu.is_available()


@unittest.skipUnless(TORCH_TWEAK_ON_XPU, "needs torch-tweak and an Intel GPU")
class TestTorchTweakModule(unittest.TestCase):
    def setUp(self):
        import torch_tweak.torch
        self.created = []

        def create(module, name, min_speedup, revision=None, **kwargs):
            self.created.append(FakeOnlineTunedModule(module, name, min_speedup=min_speedup, revision=revision, **kwargs))
            return self.created[-1]

        patcher = patch.object(torch_tweak.torch, "OnlineTunedModule", create)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_tweaked_module_keeps_its_class_and_forward_signature(self):
        component = Component()
        signature = inspect.signature(component.forward)

        tweaked = torch_tweak.tweak_module(component, "unet")

        self.assertEqual((type(tweaked), inspect.signature(tweaked.forward)), (Component, signature))

    def test_calls_with_weights_on_the_xpu_go_through_torch_tweak(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")

        result = component(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(result, "tuned")

    def test_calls_with_weights_off_the_xpu_run_the_component(self):
        component = torch_tweak.tweak_module(Component(), "unet")

        result = component(torch.zeros(1, 4))

        self.assertEqual((result.shape, self.created), ((1, 4), []))

    def test_torch_tweak_requires_four_percent_speedup_over_eager(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
        component(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(torch_tweak.TORCH_TWEAK_MIN_SPEEDUP, 1.04)
        self.assertEqual(self.created[0].min_speedup, 1.04)

    def test_torch_tweak_reads_the_shared_model_revision(self):
        with patch.object(shared, "model_revision", 3):
            component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
            component(torch.zeros(1, 4, device="xpu"))

            self.assertEqual(self.created[0].revision(), 3)
            shared.model_revision += 1
            self.assertEqual(self.created[0].revision(), 4)

    def test_vae_with_expected_upcast_is_not_tweaked(self):
        from types import SimpleNamespace
        vae = SimpleNamespace(dtype=torch.float16, config=SimpleNamespace(force_upcast=True))

        with patch.object(shared, "opts", SimpleNamespace(no_half_vae=False)):
            self.assertTrue(torch_tweak._vae_skip_tweak(vae)) # pylint: disable=protected-access

    def test_torch_tweak_runs_the_forward_of_the_class(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
        component(torch.zeros(1, 4, device="xpu"))

        result = self.created[0].module(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(result.shape, (1, 4))

    def test_offload_hook_moves_the_weights_before_torch_tweak_checks_them(self):
        try:
            import accelerate.hooks
        except ImportError:
            self.skipTest("needs accelerate")

        class MoveToXpuHook(accelerate.hooks.ModelHook):
            def pre_forward(self, module, *args, **kwargs):
                module.to("xpu")
                return args, kwargs

        component = Component()
        accelerate.hooks.add_hook_to_module(component, MoveToXpuHook())
        torch_tweak.tweak_module(component, "unet")

        result = component(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(result, "tuned")

    def test_weights_leaving_the_xpu_drop_the_tuned_shapes(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
        component(torch.zeros(1, 4, device="xpu"))
        component.to("cpu")

        component(torch.zeros(1, 4))

        self.assertEqual(self.created[0].resets, 1)

    def test_inference_tensor_buffer_does_not_break_the_wrapper(self):
        component = Component().to("xpu")
        with torch.inference_mode():
            component.register_buffer("mask", torch.ones(4, device="xpu"))

        result = torch_tweak.tweak_module(component, "unet")(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(result, "tuned")

    def test_reset_drops_the_tuned_shapes_of_every_tweaked_module(self):
        components = [torch_tweak.tweak_module(Component().to("xpu"), name) for name in ("unet", "vae_decoder")]
        for component in components:
            component(torch.zeros(1, 4, device="xpu"))

        torch_tweak.reset_torch_tweak()

        self.assertEqual([tuned.resets for tuned in self.created], [1, 1])

    def test_reset_torch_tweak_marks_dirty_with_a_reason(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
        component(torch.zeros(1, 4, device="xpu"))

        torch_tweak.reset_torch_tweak("lora change")

        self.assertEqual((self.created[0].resets, self.created[0].reasons), (1, ["lora change"]))

    def test_tweaking_a_tweaked_module_again_keeps_one_torch_tweak(self):
        component = torch_tweak.tweak_module(Component().to("xpu"), "unet")
        torch_tweak.tweak_module(component, "unet")

        component(torch.zeros(1, 4, device="xpu"))

        self.assertEqual(len(self.created), 1)

    def test_compile_with_offload_leaves_the_component_untuned(self):
        component = Component().to("xpu")

        torch_tweak.compile_torch_tweak(component, ["Model"], apply_to_components=False, offload_mode="balanced")

        self.assertNotIn("_torch_tweak", component.__dict__)

    def test_compile_without_offload_tunes_the_component(self):
        component = Component().to("xpu")

        torch_tweak.compile_torch_tweak(component, ["Model"], apply_to_components=False, offload_mode="none")

        self.assertIn("_torch_tweak", component.__dict__)

    def test_bound_method_is_returned_unchanged(self):
        component = Component()

        self.assertEqual(torch_tweak.tweak_module(component.forward, "vae_decode"), component.forward)


class TestLoraStackFlip(unittest.TestCase):
    def test_lora_flip_between_steps_bumps_the_model_revision(self):
        from modules.lora import lora_stack
        flip = {'finalized': True, 'flips': {3: ('layer',)}, 'entries': {}}

        with patch.dict(lora_stack.state, flip), patch.object(shared, "model_revision", 0):
            lora_stack.on_step(3)
            self.assertEqual(shared.model_revision, 1)

    def test_lora_factor_flip_bumps_the_parameter_version(self):
        import weakref
        from modules.lora import lora_stack

        class FactorModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.svd_up = torch.nn.Parameter(torch.zeros(4, 4))

        module = FactorModule()
        entry = {
            'module': weakref.ref(module),
            'kind': 'factor',
            'segments': ((0, 2), (2, 4), False),
            'stash': (torch.ones(4, 2), torch.ones(4, 2)),
        }
        version = module.svd_up._version # pylint: disable=protected-access
        lora_stack.apply_selection('layer', entry, 1)
        self.assertGreater(module.svd_up._version, version) # pylint: disable=protected-access


if __name__ == "__main__":
    unittest.main()
