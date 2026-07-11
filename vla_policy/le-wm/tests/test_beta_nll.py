import ast
import math
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def _load_beta_nll_loss():
    """Load the loss helper without importing training-only dependencies."""
    train_path = Path(__file__).parents[1] / "train.py"
    tree = ast.parse(train_path.read_text(encoding="utf-8"), filename=str(train_path))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_tensor_summary", "beta_nll_loss"}
    ]
    namespace = {"torch": torch}
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(train_path), "exec"),
        namespace,
    )
    return namespace["beta_nll_loss"]


beta_nll_loss = _load_beta_nll_loss()


def _test_rearrange(tensor, pattern, **axes):
    if pattern == "b t d -> (b t) d":
        return tensor.reshape(-1, tensor.size(-1))
    if pattern == "(b t) d -> b t d":
        batch_size = axes["b"]
        return tensor.reshape(batch_size, -1, tensor.size(-1))
    raise AssertionError(f"Unexpected rearrange pattern in test: {pattern}")


def _load_jepa_members():
    """Load JEPA without requiring einops or the full training environment."""
    jepa_path = Path(__file__).parents[1] / "jepa.py"
    tree = ast.parse(jepa_path.read_text(encoding="utf-8"), filename=str(jepa_path))
    members = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name
            in {
                "detach_clone",
                "_logvar_summary",
                "_check_finite_logvar",
                "_sample_latent",
            }
        )
        or (isinstance(node, ast.ClassDef) and node.name == "JEPA")
    ]
    namespace = {
        "F": F,
        "math": math,
        "nn": nn,
        "rearrange": _test_rearrange,
        "torch": torch,
    }
    exec(
        compile(ast.Module(body=members, type_ignores=[]), str(jepa_path), "exec"),
        namespace,
    )
    return namespace["JEPA"], namespace["_sample_latent"]


JEPA, sample_latent = _load_jepa_members()


class BetaNLLLossTest(unittest.TestCase):
    def test_beta_zero_matches_gaussian_nll(self):
        pred_mu = torch.tensor([-0.4, 0.8, 1.3])
        log_var = torch.tensor([-1.2, 0.3, 1.1])
        target = torch.tensor([0.2, -0.1, 1.8])

        actual, _ = beta_nll_loss(
            pred_mu, log_var, target, beta=0.0, reduction="mean"
        )
        expected = 0.5 * (
            torch.exp(-log_var) * (target - pred_mu).square() + log_var
        ).mean()

        torch.testing.assert_close(actual, expected)

    def test_beta_one_mean_gradient_matches_residual(self):
        pred_mu = torch.tensor([-0.4, 0.8, 1.3], requires_grad=True)
        log_var = torch.tensor([-1.2, 0.3, 1.1], requires_grad=True)
        target = torch.tensor([0.2, -0.1, 1.8])

        loss, _ = beta_nll_loss(
            pred_mu, log_var, target, beta=1.0, reduction="sum"
        )
        (actual_grad,) = torch.autograd.grad(loss, pred_mu)

        torch.testing.assert_close(actual_grad, pred_mu.detach() - target)

    def test_general_beta_mean_gradient(self):
        beta = 0.37
        pred_mu = torch.tensor([-0.4, 0.8, 1.3], requires_grad=True)
        log_var = torch.tensor([-1.2, 0.3, 1.1], requires_grad=True)
        target = torch.tensor([0.2, -0.1, 1.8])

        loss, _ = beta_nll_loss(
            pred_mu, log_var, target, beta=beta, reduction="sum"
        )
        (actual_grad,) = torch.autograd.grad(loss, pred_mu)
        expected_grad = torch.exp((beta - 1.0) * log_var.detach()) * (
            pred_mu.detach() - target
        )

        torch.testing.assert_close(actual_grad, expected_grad)

    def test_general_beta_log_variance_gradient(self):
        beta = 0.63
        pred_mu = torch.tensor([-0.4, 0.8, 1.3], requires_grad=True)
        log_var = torch.tensor([-1.2, 0.3, 1.1], requires_grad=True)
        target = torch.tensor([0.2, -0.1, 1.8])

        loss, _ = beta_nll_loss(
            pred_mu, log_var, target, beta=beta, reduction="sum"
        )
        (actual_grad,) = torch.autograd.grad(loss, log_var)
        residual_sq = (target - pred_mu.detach()).square()
        expected_grad = 0.5 * torch.exp(beta * log_var.detach()) * (
            1.0 - torch.exp(-log_var.detach()) * residual_sq
        )

        torch.testing.assert_close(actual_grad, expected_grad)

    def test_outer_beta_weight_is_stop_gradient(self):
        beta = 0.6
        pred_mu = torch.tensor([1.7], requires_grad=True)
        log_var = torch.tensor([0.4], requires_grad=True)
        target = torch.tensor([0.2])

        loss, _ = beta_nll_loss(
            pred_mu, log_var, target, beta=beta, reduction="sum"
        )
        (actual_grad,) = torch.autograd.grad(loss, log_var)
        residual_sq = (target - pred_mu.detach()).square()
        weight = torch.exp(beta * log_var.detach())
        kernel = 0.5 * (
            torch.exp(-log_var.detach()) * residual_sq + log_var.detach()
        )
        expected_grad = 0.5 * weight * (
            1.0 - torch.exp(-log_var.detach()) * residual_sq
        )
        non_detached_grad = expected_grad + beta * weight * kernel

        torch.testing.assert_close(actual_grad, expected_grad)
        self.assertFalse(torch.allclose(actual_grad, non_detached_grad))

    def test_finite_log_variance_is_not_clipped(self):
        pred_mu = torch.tensor([0.1, -0.2])
        log_var = torch.tensor([-6.0, 3.0])
        target = torch.tensor([0.4, 0.5])

        actual, stats = beta_nll_loss(
            pred_mu, log_var, target, beta=0.5, reduction="none"
        )
        residual_sq = (target - pred_mu).square()
        expected = torch.exp(0.5 * log_var) * 0.5 * (
            torch.exp(-log_var) * residual_sq + log_var
        )

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(stats["pred_logvar_min"], log_var.min())
        torch.testing.assert_close(stats["pred_logvar_max"], log_var.max())

    def test_non_finite_log_variance_fails_fast(self):
        pred_mu = torch.tensor([0.0])
        target = torch.tensor([1.0])

        for value in (float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    FloatingPointError, "Non-finite log-variance"
                ):
                    beta_nll_loss(
                        pred_mu,
                        torch.tensor([value]),
                        target,
                        beta=0.5,
                    )

    def test_reductions_and_beta_validation(self):
        pred_mu = torch.tensor([0.0, 1.0], requires_grad=True)
        log_var = torch.tensor([0.2, -0.3], requires_grad=True)
        target = torch.tensor([1.0, -1.0])

        elementwise, stats = beta_nll_loss(
            pred_mu, log_var, target, beta=0.5, reduction="none"
        )
        mean_loss, _ = beta_nll_loss(
            pred_mu, log_var, target, beta=0.5, reduction="mean"
        )
        sum_loss, _ = beta_nll_loss(
            pred_mu, log_var, target, beta=0.5, reduction="sum"
        )

        torch.testing.assert_close(mean_loss, elementwise.mean())
        torch.testing.assert_close(sum_loss, elementwise.sum())
        self.assertTrue(all(not value.requires_grad for value in stats.values()))
        for beta in (-0.1, 1.1):
            with self.assertRaisesRegex(ValueError, "beta must be in"):
                beta_nll_loss(pred_mu, log_var, target, beta=beta)
        with self.assertRaisesRegex(ValueError, "reduction must be"):
            beta_nll_loss(pred_mu, log_var, target, reduction="median")

    def test_bfloat16_inputs_are_computed_in_float32(self):
        pred_mu = torch.tensor([0.2, -0.3], dtype=torch.bfloat16)
        log_var = torch.tensor([-0.7, 0.9], dtype=torch.bfloat16)
        target = torch.tensor([0.8, 0.1], dtype=torch.bfloat16)

        loss, stats = beta_nll_loss(pred_mu, log_var, target, beta=0.5)

        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(all(value.dtype == torch.float32 for value in stats.values()))

    def test_variance_diagnostic_overflow_fails_fast(self):
        with self.assertRaisesRegex(
            FloatingPointError,
            "Non-finite Beta-NLL variance diagnostics",
        ):
            beta_nll_loss(
                torch.zeros(1),
                torch.tensor([100.0]),
                torch.zeros(1),
                beta=0.0,
            )


class JEPALogVarianceTest(unittest.TestCase):
    def test_predict_returns_unbounded_log_variance(self):
        class FixedPredictor(nn.Module):
            def forward(self, emb, act_emb):
                del act_emb
                values = emb.new_tensor([0.1, -0.2, -6.0, 3.0])
                return values.reshape(1, 1, 4).expand(
                    emb.size(0), emb.size(1), -1
                )

        model = JEPA(
            encoder=nn.Identity(),
            predictor=FixedPredictor(),
            action_encoder=nn.Identity(),
        )
        emb = torch.zeros(1, 1, 2)
        pred_mu, pred_logvar = model.predict(emb, torch.zeros_like(emb))

        torch.testing.assert_close(pred_mu, torch.tensor([[[0.1, -0.2]]]))
        torch.testing.assert_close(pred_logvar, torch.tensor([[[-6.0, 3.0]]]))

    def test_sampling_uses_float32_and_restores_mean_dtype(self):
        pred_mu = torch.tensor([[[0.25, -0.5]]], dtype=torch.bfloat16)
        pred_logvar = torch.tensor([[[-6.0, 3.0]]], dtype=torch.bfloat16)

        pred_emb = sample_latent(
            pred_mu,
            pred_logvar,
            sample=False,
            context="test",
        )

        self.assertEqual(pred_emb.dtype, pred_mu.dtype)
        self.assertEqual(pred_emb.device, pred_mu.device)
        torch.testing.assert_close(pred_emb, pred_mu)

    def test_sampling_fails_fast_on_standard_deviation_overflow(self):
        with self.assertRaisesRegex(
            FloatingPointError,
            "non-finite standard deviation.*log_var_min=.*log_var_max=.*log_var_mean=",
        ):
            sample_latent(
                torch.zeros(1),
                torch.tensor([200.0]),
                sample=True,
                context="test",
            )


if __name__ == "__main__":
    unittest.main()
