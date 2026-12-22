# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Focused RL math, structural invariant, schedule, and safetensors contract tests.

Cleanly skips when `torch` is unavailable so bare-Python environments exit 0, while
running in full inside `train/.venv` and Blackwell CI/training hosts.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
if str(_TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAIN_ROOT))

try:
    import torch
    from torch import nn

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


def _ensure_native_stub_if_missing() -> None:
    """Prefer real `_retaim_native`; install a v6.0-final stub only when absent."""
    if "retaim_train" in sys.modules:
        return
    if importlib.util.find_spec("retaim_train._retaim_native") is not None:
        return

    pkg = types.ModuleType("retaim_train")
    pkg.__path__ = [str(_TRAIN_ROOT / "retaim_train")]
    sys.modules["retaim_train"] = pkg

    native_stub = types.ModuleType("retaim_train._retaim_native")
    native_stub.ARCH_NAME = "v6.0-final-alt-a1-qwen-g132"
    native_stub.VOCAB_HASH_HEX = "0" * 16
    native_stub.ACTOR_OBS_DIM = 2436
    native_stub.GLOBAL_FEAT_DIM = 132
    native_stub.NUM_ENTITY_TOKENS = 96
    native_stub.CORE_TOKENS = 32
    native_stub.CONTEXT_TOKENS = 64
    native_stub.TOKEN_FEAT_DIM = 24
    native_stub.CHAR_EQUIP_SLOTS = 24
    native_stub.PRIVILEGED_DIM = 64
    native_stub.ACTION_SPACE_SIZE = 122
    native_stub.NUM_REROLL_PRESETS = 16
    native_stub.PLAY_TARGETS_PER_CARD = 5
    native_stub.VOCAB_SIZE = 8192
    native_stub.DENSE_VOCAB_SIZE = 5400
    native_stub.STATIC_SEM_DIM = 64
    native_stub.HL_NUM_BINS = 31
    native_stub.HL_VMIN = -1.5
    native_stub.HL_VMAX = 1.5
    native_stub.MY_CHARS_TOK_START = 0
    native_stub.OPP_CHARS_TOK_START = 3
    native_stub.MY_HANDS_TOK_START = 6
    native_stub.ACTIVE_SKILLS_TOK_START = 16
    native_stub.MY_SUPPORTS_TOK_START = 21
    native_stub.OPP_SUMMONS_TOK_START = 25
    native_stub.GLOBAL_CLS_TOK_IDX = 29
    native_stub.REGISTER_TOK_IDX = 31
    native_stub.HAND_BANK_FEAT_START = 14
    native_stub.HAND_BANK_FEAT_END = 19
    native_stub.SELECT_CANDS_TOK_START = 32
    native_stub.MY_SUMMONS_TOK_START = 37
    native_stub.OPP_KNOWN_HAND_TOK_START = 83
    native_stub.MAX_OPP_KNOWN_HAND = 4
    native_stub.OPP_DECK_TOK_IDX = 95
    native_stub.SAFETENSORS_DIMS_STR = "2436,96,24,122,64,64"
    native_stub.upstream_info = lambda: ("stub", "stub")
    native_stub.hl_bin_centers = lambda: [float(-1.5 + 3.0 * i / 30.0) for i in range(31)]
    native_stub.dense_to_vocab_lut = lambda: list(range(5400))
    native_stub.static_sem_table = lambda: [0.0] * (8192 * 64)
    sys.modules["retaim_train._retaim_native"] = native_stub

    if not HAS_SAFETENSORS:
        st_pkg = types.ModuleType("safetensors")
        st_pkg.safe_open = lambda *_a, **_kw: None
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *_a, **_kw: {}
        st_torch.save_file = lambda *_a, **_kw: None
        sys.modules["safetensors"] = st_pkg
        sys.modules["safetensors.torch"] = st_torch


def _load_modules():
    _ensure_native_stub_if_missing()
    from retaim_train import eval as eval_mod
    from retaim_train import model as model_mod
    from retaim_train import sliced_muon
    from retaim_train import train as train_mod

    return model_mod, sliced_muon, train_mod, eval_mod


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestRlMathContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.model_mod, self.sm, self.train_mod, self.eval_mod = _load_modules()

    def test_rnad_kl_and_ev_invariance_under_sp0_duplication(self) -> None:
        def run_case(n_non_sp: int) -> tuple[float, float, float]:
            bsz = 2 + n_non_sp
            act_dim = 122
            hl_bins = 31
            mask = torch.zeros((bsz, act_dim), dtype=torch.float32)
            mask[:, :8] = 1.0
            logits = torch.full((bsz, act_dim), -1e9, dtype=torch.float32)
            logits[:, :8] = 0.0
            lp = torch.log_softmax(logits, dim=1)

            reg_lp = torch.where(mask > 0.5, lp, torch.zeros_like(lp))
            reg_lp[0, :8] = lp[0, :8] - 1.2
            reg_lp[1, :8] = lp[1, :8] - 0.8
            if n_non_sp > 0:
                reg_lp[2:, :8] = lp[2:, :8] - 9.0  # Huge KL on sp=0 rows must NOT affect rnad_kl

            ret = torch.full((bsz,), 1.0, dtype=torch.float32)
            ret[0] = 1.0
            ret[1] = -1.0
            hl_centers = torch.linspace(-1.5, 1.5, hl_bins).view(1, hl_bins)
            v_oracle_logits = torch.full((bsz, hl_bins), -20.0, dtype=torch.float32)
            v_oracle_logits[0, 25] = 20.0
            v_oracle_logits[1, 5] = 20.0
            if n_non_sp > 0:
                v_oracle_logits[2:, 5] = 20.0  # Inverted on sp=0 rows
            p_win_logit = torch.full((bsz,), -10.0, dtype=torch.float32)
            p_win_logit[0] = 10.0
            p_win_logit[1] = -10.0

            class _Dummy(nn.Module):
                def forward_all(self, *_args):
                    return self.model_out

            dummy = _Dummy()
            dummy.model_out = self.model_mod.ForwardAllOut(
                log_probs=lp.clone().requires_grad_(True),
                v_oracle_logits=v_oracle_logits.clone().requires_grad_(True),
                oracle_win_logit=torch.zeros((bsz,), requires_grad=True),
                p_win_logit=p_win_logit.clone().requires_grad_(True),
                belief_pred=torch.zeros((bsz, 64), requires_grad=True),
                aux_eor_hp=torch.zeros((bsz,), requires_grad=True),
                aux_eor_ko=torch.zeros((bsz, 2), requires_grad=True),
                aux_char_surv=torch.zeros((bsz, 6), requires_grad=True),
            )

            tgt = torch.zeros((bsz, 9), dtype=torch.float32)
            tgt[:, 3] = ret
            tgt[:, 4] = (ret > 0.0).float()
            tgt[:, 5] = 1.0
            tgt[:2, 6] = 1.0

            _, m = self.train_mod._compute_ppo_loss(
                dummy,
                torch.zeros((bsz, 10)),
                torch.zeros((bsz, 96), dtype=torch.int32),
                torch.zeros((bsz, 24), dtype=torch.int32),
                torch.zeros((bsz, 64)),
                mask,
                torch.zeros((bsz,), dtype=torch.int32),
                tgt,
                torch.full((bsz, hl_bins), 1.0 / hl_bins),
                torch.zeros((bsz, 2)),
                torch.zeros((bsz, 6)),
                reg_lp,
                torch.full((1, 32), 1.0 / 32.0),
                hl_centers,
                clip_coef=0.2,
                vf_coef=0.18,
                belief_coef=0.25,
                cur_ent_coef=0.015,
                lambda_kl=0.05,
                amp_dtype=None,
                sp_only_value_loss=True,
                pwin_z_weight=0.5,
            )
            return m[9].item(), m[10].item(), m[11].item()

        base_rkl, base_vo, base_vp = run_case(0)
        dup_rkl, dup_vo, dup_vp = run_case(6)
        self.assertAlmostEqual(base_rkl, 1.0, places=5)
        self.assertAlmostEqual(dup_rkl, base_rkl, places=5)
        self.assertAlmostEqual(dup_vo, base_vo, places=5)
        self.assertAlmostEqual(dup_vp, base_vp, places=5)

    def test_schedule_milestones_cosine_and_wsd(self) -> None:
        total = 100
        # WSD: plateau stays flat at peak for lr, ent_coef, and rnad_eta, then decays smoothly
        for i in range(10, 85):
            self.assertAlmostEqual(
                self.train_mod.compute_lr(i, total, 2.5e-4, 10, 0.10, "wsd"),
                2.5e-4,
                places=12,
            )
            self.assertAlmostEqual(
                self.train_mod.compute_ent_coef(i, total, 0.015, 0.004, "wsd", warmup_updates=10),
                0.015,
                places=12,
            )
            self.assertAlmostEqual(
                self.train_mod.compute_rnad_eta(i, total, 0.025, 0.005, 0.015, 0.004, "wsd", warmup_updates=10),
                0.025,
                places=12,
            )
        wsd_ents = [
            self.train_mod.compute_ent_coef(i, total, 0.015, 0.004, "wsd", warmup_updates=10)
            for i in range(85, 100)
        ]
        wsd_etas = [
            self.train_mod.compute_rnad_eta(i, total, 0.025, 0.005, 0.015, 0.004, "wsd", warmup_updates=10)
            for i in range(85, 100)
        ]
        self.assertAlmostEqual(wsd_ents[0], 0.015, places=12)
        self.assertAlmostEqual(wsd_ents[-1], 0.004, places=12)
        self.assertAlmostEqual(wsd_etas[0], 0.025, places=12)
        self.assertAlmostEqual(wsd_etas[-1], 0.005, places=12)
        for i in range(len(wsd_ents) - 1):
            self.assertGreaterEqual(wsd_ents[i], wsd_ents[i + 1])
            self.assertGreaterEqual(wsd_etas[i], wsd_etas[i + 1])

        # Cosine: decays smoothly across the full run
        cos_ents = [
            self.train_mod.compute_ent_coef(i, total, 0.015, 0.004, "cosine")
            for i in range(total)
        ]
        self.assertAlmostEqual(cos_ents[0], 0.015, places=12)
        self.assertLess(cos_ents[50], 0.015)
        self.assertGreater(cos_ents[50], 0.004)
        self.assertAlmostEqual(cos_ents[-1], 0.004, delta=1e-4)

    def test_id_dropout_preserves_slot_vec_and_char_ids(self) -> None:
        torch.manual_seed(7)
        cfg = self.model_mod.RetaimNetConfig(
            d_model=64, n_heads=4, n_layers=2, id_dropout=0.5, attn_backend="math"
        )
        net = self.model_mod.RetaimNet(cfg).train()
        with torch.no_grad():
            net.equip_slot_emb.weight.copy_(
                torch.arange(1, 5, dtype=torch.float32).view(4, 1).expand(4, 32)
            )
            net.id_emb.weight.fill_(2.0)
            net.id_emb.weight[0].zero_()
            net.static_sem.fill_(3.0)
            net.static_sem[0].zero_()

        bsz = 2
        obs = torch.zeros((bsz, self.model_mod.ACTOR_OBS_DIM), dtype=torch.float32)
        tok = torch.arange(1, 97, dtype=torch.int32).unsqueeze(0).expand(bsz, -1).contiguous()
        eq = torch.zeros((bsz, self.model_mod.CHAR_EQUIP_SLOTS), dtype=torch.int32)
        # Set slots 0 and 2 on char 0, slot 1 on char 3
        eq[:, 0] = 11
        eq[:, 2] = 13
        eq[:, 13] = 17
        eq_present_expected = (eq > 0).float().view(bsz, 6, 4, 1)

        captured_eq_in: list[torch.Tensor] = []
        captured_remapped: list[torch.Tensor] = []
        orig_remap = net._remap_dense_ids

        def spy_remap(ids: torch.Tensor) -> torch.Tensor:
            captured_remapped.append(ids.detach().clone())
            return orig_remap(ids)

        hook = net.char_equip_fc.register_forward_hook(
            lambda _m, inp, _out: captured_eq_in.append(inp[0].detach().clone())
        )
        try:
            with (
                mock.patch.object(net, "_remap_dense_ids", side_effect=spy_remap),
                mock.patch("torch.rand", side_effect=lambda shape, **_kw: torch.ones(shape)),
            ):
                net.encode_backbone(obs, tok, eq, need_policy_tensors=False)
        finally:
            hook.remove()

        self.assertEqual(len(captured_remapped), 1)
        self.assertEqual(len(captured_eq_in), 1)

        ids_seen = captured_remapped[0]
        # Raw IDs stay un-dropped before `_remap_dense_ids` so `STATIC_SEM` lookup stays intact.
        self.assertTrue(torch.equal(ids_seen, torch.cat((tok, eq), dim=1)))

        # `char_equip_fc` input is cat((char_eq_sum [32], char_eq_sem_sum [64]))
        eq_in = captured_eq_in[0]
        eq_sum = eq_in[:, :, :32]
        eq_sem_sum = eq_in[:, :, 32:]
        slot_vec = net.equip_slot_emb.weight.detach().view(1, 1, 4, 32)
        expected_slot_sum = (slot_vec * eq_present_expected).sum(dim=2)
        expected_eq_sem_sum = (
            net._lookup_static_sem(net._remap_dense_ids(eq), torch.float32).view(bsz, 6, 4, 64) * eq_present_expected
        ).sum(dim=2)
        # `eq_vec` drops to 0 while `slot_vec * eq_present_4d` and `eq_sem` BOTH survive!
        self.assertTrue(torch.allclose(eq_sum, expected_slot_sum, atol=1e-6))
        self.assertTrue(torch.allclose(eq_sem_sum, expected_eq_sem_sum, atol=1e-6))

    def test_structural_muon_classifier_real_model(self) -> None:
        for use_relu_sq in (True, False):
            cfg = self.model_mod.RetaimNetConfig(
                d_model=128,
                n_heads=32,  # Deliberately >= 32 so name exclusions MUST guard Qwen gates
                n_layers=4,
                use_relu_sq=use_relu_sq,
                actor_h3_blocks=1,
                critic_h3_blocks=1,
                attn_backend="math",
            )
            net = self.model_mod.RetaimNet(cfg)
            muon_names: set[str] = set()
            for name, p in net.named_parameters():
                cls = self.sm.classify_param_for_muon(name, p, include_qkv=True)
                if cls > 0:
                    muon_names.add(name)
                    for forbidden in (
                        "cross_gate",
                        "self_gate",
                        "ptr_ctx_gate",
                        "emb",
                        "norm",
                        "bias",
                        "ptr_card_q",
                        "ptr_my_char_k",
                        "head_meta",
                        "critic_hl",
                        "critic_win",
                        "pwin_fc",
                        "belief_fc2",
                        "aux_",
                        "token_fc",
                        "global_fc",
                        "char_equip_fc",
                    ):
                        self.assertNotIn(forbidden, name.lower(), f"Forbidden param in Muon: {name}")
            if not use_relu_sq:
                self.assertIn("blocks.0.gate_up.weight", muon_names)
            self.assertIn("blocks.0.qkv.weight", muon_names)
            self.assertIn("cross_kv.weight", muon_names)

            # Verify Qwen gates explicitly classify as 0 even when shape is [32, 128]
            for gate_name in ("blocks.0.cross_gate.weight", "blocks.0.self_gate.weight", "ptr_ctx_gate.weight"):
                p = dict(net.named_parameters())[gate_name]
                self.assertEqual(p.shape, (32, 128))
                self.assertEqual(self.sm.classify_param_for_muon(gate_name, p, include_qkv=True), 0)

    def test_sliced_muon_matches_torch_muon_and_deepcopy(self) -> None:
        if not hasattr(torch.optim, "Muon"):
            self.skipTest("torch.optim.Muon not available in this PyTorch version")
        torch.manual_seed(17)
        base = torch.randn(128, 128)
        grad = torch.randn(128, 128)
        p_s = nn.Parameter(base.clone())
        p_r = nn.Parameter(base.clone())
        p_s.grad = grad.clone()
        p_r.grad = grad.clone()
        opt_s = self.sm.SlicedMuon([{"params": [p_s], "slice_dim0": 1}], lr=2e-4, weight_decay=1e-3)
        opt_r = torch.optim.Muon(
            [p_r], lr=2e-4, weight_decay=1e-3, momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw"
        )
        opt_s.step()
        opt_r.step()
        self.assertLess((p_s.detach() - p_r.detach()).abs().max().item(), 1e-4)

        saved = copy.deepcopy(opt_s.state_dict())
        p_c = nn.Parameter(p_s.detach().clone())
        opt_c = self.sm.SlicedMuon([{"params": [p_c], "slice_dim0": 1}], lr=2e-4, weight_decay=1e-3)
        opt_c.load_state_dict(saved)
        g2 = torch.randn_like(base)
        p_s.grad = g2.clone()
        p_c.grad = g2.clone()
        opt_s.step()
        opt_c.step()
        self.assertTrue(torch.equal(p_s.detach(), p_c.detach()))

    def test_forward_search_smoke_matches_search_with_belief(self) -> None:
        torch.manual_seed(19)
        cfg = self.model_mod.RetaimNetConfig(d_model=64, n_heads=4, n_layers=2, attn_backend="math")
        net = self.model_mod.RetaimNet(cfg).eval()
        bsz = 3
        obs = torch.randn((bsz, self.model_mod.ACTOR_OBS_DIM))
        tok = torch.randint(0, 50, (bsz, self.model_mod.NUM_ENTITY_TOKENS), dtype=torch.int32)
        eq = torch.randint(0, 50, (bsz, self.model_mod.CHAR_EQUIP_SLOTS), dtype=torch.int32)
        mask = torch.zeros((bsz, self.model_mod.ACTION_SPACE_SIZE))
        mask[:, :6] = 1.0
        with torch.no_grad():
            lp, val = net.forward_search(obs, tok, eq, mask)
            lp_b, val_b, _ = net.forward_search_with_belief(obs, tok, eq, mask)
        self.assertEqual(lp.shape, (bsz, self.model_mod.ACTION_SPACE_SIZE))
        self.assertEqual(val.shape, (bsz,))
        self.assertTrue(torch.allclose(lp, lp_b, atol=1e-6))
        self.assertTrue(torch.allclose(val, val_b, atol=1e-6))
        self.assertTrue(callable(self.eval_mod.evaluate_pool_detailed))

    @unittest.skipUnless(HAS_SAFETENSORS, "safetensors is not installed in this environment")
    def test_load_and_verify_safetensors_tamper_and_legacy(self) -> None:
        from safetensors.torch import save_file as st_save_file

        cfg = self.model_mod.RetaimNetConfig(
            d_model=64, n_heads=4, n_layers=2, ffn_mult=2, actor_h3_blocks=0, critic_h3_blocks=1, attn_backend="math"
        )
        net = self.model_mod.RetaimNet(cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.safetensors"
            self.model_mod.export_safetensors(net.state_dict(), p_ok, cfg, dtype=torch.float32)
            loaded = self.model_mod.load_and_verify_safetensors(p_ok, cfg)
            self.assertEqual(set(loaded.keys()), set(net.state_dict().keys()))

            # Tampered ffn_mult must fail closed
            meta_bad = dict(cfg.metadata_dict())
            meta_bad["ffn_mult"] = "3"
            p_bad = Path(td) / "bad.safetensors"
            st_save_file({"w": torch.zeros(4)}, str(p_bad), metadata=meta_bad)
            with self.assertRaises(ValueError):
                self.model_mod.load_and_verify_safetensors(p_bad, cfg)

            # Legacy 8-key checkpoint rejected by default, accepted with allow_legacy_arch=True
            meta_legacy = {
                "arch": "v5_legacy_test",
                "vocab_hash": cfg.metadata_dict()["vocab_hash"],
                "dims": cfg.metadata_dict()["dims"],
                "d_model": "64",
                "n_heads": "4",
                "n_layers": "2",
                "use_relu_sq": "true",
                "weight_layout": "pytorch",
            }
            p_legacy = Path(td) / "legacy.safetensors"
            st_save_file({"w": torch.zeros(4)}, str(p_legacy), metadata=meta_legacy)
            with self.assertRaises(ValueError):
                self.model_mod.load_and_verify_safetensors(p_legacy, cfg)
            leg_sd = self.model_mod.load_and_verify_safetensors(p_legacy, cfg, allow_legacy_arch=True)
            self.assertIn("w", leg_sd)

    def test_validate_train_cfg_fail_fast(self) -> None:
        base = self.train_mod.preset_config("cpu")
        self.train_mod.validate_train_cfg(base)

        bad_cases = [
            {"blend_decks_path": "decks/meta.toml", "blend_ratio": 0.0},
            {"blend_decks_path": "decks/meta.toml", "blend_ratio": 1.0},
            {"blend_decks_path": None, "blend_ratio": 0.25},
            {"resume_path": "ckpt_a", "init_from_path": "ckpt_b.safetensors"},
            {"keep_pfsp_from": "ckpt_a", "init_from_path": None},
            {"ffn_mult": 0},
            {"d_model": 65, "n_heads": 4},
            {"num_envs": 32, "rollout_steps": 32, "minibatch_size": 300},
            {"mutate_ratio": 1.5},
            {"gamma": 0.0},
        ]
        for patch in bad_cases:
            cfg = copy.deepcopy(base)
            for k, v in patch.items():
                setattr(cfg, k, v)
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {patch}"):
                self.train_mod.validate_train_cfg(cfg)


if __name__ == "__main__":
    unittest.main()
