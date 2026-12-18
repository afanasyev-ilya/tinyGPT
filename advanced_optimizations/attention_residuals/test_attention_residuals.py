import math
import unittest

import torch

from model import AttnRes, ModelConfig, TinyGPT


class AttentionResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1337)
        torch.set_num_threads(1)

    def test_zero_query_is_mean_and_raw_values_are_preserved(self):
        layer = AttnRes(4)
        history = [torch.randn(2, 3, 4) * scale for scale in (1, 7, 0.1)]
        out, weights = layer(history, return_weights=True)
        torch.testing.assert_close(weights, torch.full((3, 2, 3), 1 / 3))
        torch.testing.assert_close(out, torch.stack(history).mean(0))

    def test_numerical_example_and_independent_token_selection(self):
        layer = AttnRes(2)
        with torch.no_grad():
            layer.query.copy_(torch.tensor([0.0, -math.log(2)]))
        history = [torch.tensor(v).view(1, 1, 2) for v in ([1., 1.], [1., -1.], [-1., 1.])]
        out, weights = layer(history, return_weights=True)
        torch.testing.assert_close(weights[:, 0, 0], torch.tensor([1/6, 4/6, 1/6]))
        torch.testing.assert_close(out[0, 0], torch.tensor([2/3, -1/3]))
        with torch.no_grad():
            layer.query.copy_(torch.tensor([1., 0.]))
        history = [torch.tensor([[[1., 1.], [-1., 1.]]]),
                   torch.tensor([[[-1., 1.], [1., 1.]]])]
        _, weights = layer(history, return_weights=True)
        torch.testing.assert_close(weights[:, 0, 0], torch.tensor([.880797, .119203]))
        torch.testing.assert_close(weights[:, 0, 1], weights[:, 0, 0].flip(0))
        changed = [v.clone() for v in history]
        changed[0][0, 1] = torch.tensor([50., 3.])
        torch.testing.assert_close(layer(changed)[0, 0], layer(history)[0, 0])

    def test_gradient_reference(self):
        layer = AttnRes(3)
        layer.query.data.normal_()
        sources = [torch.randn(2, 2, 3, requires_grad=True) for _ in range(3)]
        out = layer(sources)
        # Независимый reference по одному токену; FP32 соответствует forward.
        rows = []
        for b in range(2):
            tokens = []
            for t in range(2):
                vals = torch.stack([v[b, t].float() for v in sources])
                keys = vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + 1e-6)
                keys = keys * layer.norm.weight.float()
                scores = (keys * layer.query.float()).sum(-1)
                tokens.append((scores.softmax(0)[:, None] * vals).sum(0))
            rows.append(torch.stack(tokens))
        reference = torch.stack(rows)
        torch.testing.assert_close(out, reference)
        inputs = sources + [layer.query, layer.norm.weight]
        actual_grads = torch.autograd.grad(out.square().sum(), inputs, retain_graph=True)
        reference_grads = torch.autograd.grad(reference.square().sum(), inputs)
        for actual, expected in zip(actual_grads, reference_grads):
            torch.testing.assert_close(actual, expected)
            self.assertTrue(torch.isfinite(actual).all())
            self.assertGreater(actual.abs().sum().item(), 0)

    def test_full_model_sources_causality_and_backward(self):
        config = ModelConfig(11, block_size=8, n_embd=16, n_heads=4, n_layers=3, dropout=0)
        model = TinyGPT(config)
        observed = []
        hooks = [m.register_forward_pre_hook(lambda module, args: observed.append(len(args[0])))
                 for m in model.modules() if isinstance(m, AttnRes)]
        idx = torch.randint(11, (2, 8))
        logits, loss = model(idx, idx.roll(-1, 1))
        self.assertEqual(observed, list(range(1, 8)))
        for hook in hooks:
            hook.remove()
        changed = idx.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 11
        torch.testing.assert_close(logits[:, :4], model(changed)[0][:, :4])
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(model.final_res.query.grad.abs().sum().item(), 0)
        self.assertEqual(model.blocks[0].attn_res.query.grad.abs().sum().item(), 0)
        self.assertEqual(model.generate(idx[:, :1], 10).shape, (2, 11))

    def test_manual_and_sdpa_agree(self):
        config = ModelConfig(11, block_size=8, n_embd=16, n_heads=4, n_layers=2, dropout=0)
        sdpa = TinyGPT(config)
        manual = TinyGPT(ModelConfig(**{**vars(config), "attention_backend": "manual"}))
        manual.load_state_dict(sdpa.state_dict())
        for layer in sdpa.modules():
            if isinstance(layer, AttnRes):
                layer.query.data.normal_(std=.2)
        manual.load_state_dict(sdpa.state_dict())
        idx = torch.randint(11, (2, 8))
        out_a, loss_a = sdpa(idx, idx.roll(-1, 1))
        out_b, loss_b = manual(idx, idx.roll(-1, 1))
        torch.testing.assert_close(out_a, out_b, atol=1e-6, rtol=1e-5)
        loss_a.backward()
        loss_b.backward()
        for a, b in zip(sdpa.parameters(), manual.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)

    def test_small_batch_can_be_overfit(self):
        model = TinyGPT(ModelConfig(7, block_size=8, n_embd=16, n_heads=2, n_layers=2, dropout=0))
        idx = torch.arange(8).view(1, 8) % 7
        targets = (idx + 1) % 7
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        initial = model(idx, targets)[1].item()
        for _ in range(70):
            optimizer.zero_grad(set_to_none=True)
            loss = model(idx, targets)[1]
            loss.backward()
            optimizer.step()
        self.assertLess(model(idx, targets)[1].item(), initial * .1)

    def test_baseline_shares_initialization_and_rng_with_full_attnres(self):
        config = ModelConfig(11, block_size=8, n_embd=16, n_heads=4, n_layers=3, dropout=0)
        torch.manual_seed(1337)
        full = TinyGPT(config)
        full_rng = torch.get_rng_state()
        torch.manual_seed(1337)
        baseline = TinyGPT(ModelConfig(**{**vars(config), "residual_mode": "standard"}))
        self.assertTrue(torch.equal(full_rng, torch.get_rng_state()))
        self.assertFalse(any(isinstance(m, AttnRes) for m in baseline.modules()))
        full_state = full.state_dict()
        for name, value in baseline.state_dict().items():
            torch.testing.assert_close(value, full_state[name], rtol=0, atol=0)
        idx = torch.randint(11, (2, 8))
        x = baseline.token_embedding_table(idx) + baseline.position_embedding_table(torch.arange(8))
        for block in baseline.blocks:
            x = x + block.sa(block.ln1(x))
            x = x + block.ffwd(block.ln2(x))
        reference = baseline.lm_head(baseline.ln_f(x))
        actual, loss = baseline(idx, idx.roll(-1, 1))
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        changed = idx.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 11
        torch.testing.assert_close(actual[:, :4], baseline(changed)[0][:, :4])
        loss.backward()
        for parameter in baseline.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertEqual(baseline.generate(idx[:, :1], 10).shape, (2, 11))


if __name__ == "__main__":
    unittest.main()
