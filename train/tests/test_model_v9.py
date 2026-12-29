# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit tests for `GTS-IR-Net`, `RetaimNetV9` (`v9-Base` / `v9-Deep`), and `rebake_gts_ir.py`."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open

from retaim_train import _retaim_native as native
from retaim_train.gts_ir_net import (
    GTS_IR_HEADER_BYTES,
    GtsIrNet,
    load_embedded_gts_ir,
    parse_gts_ir_binary,
)
from retaim_train.model_v9 import (
    MY_DECK_SLOTS,
    RetaimNetV9,
    RetaimNetV9Config,
    export_safetensors_v9,
    load_and_verify_safetensors_v9,
    radial_soft_cap,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rebake_gts_ir import rebake_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[2]
META_TOML = REPO_ROOT / "decks" / "meta.toml"


def _sample_real_v9_batch(n: int = 8) -> dict[str, torch.Tensor]:
    env = native.PyBatchEnv(n, 20261225, 0.0, str(META_TOML), 0.0)
    env.configure_v9_curriculum(None, [0.25, 0.20, 0.40, 0.15])
    bufs = {
        "actor_obs": torch.zeros((n, native.ACTOR_OBS_DIM), dtype=torch.float32),
        "critic_priv": torch.zeros((n, native.PRIVILEGED_DIM), dtype=torch.float32),
        "token_ids": torch.zeros((n, native.NUM_ENTITY_TOKENS), dtype=torch.int32),
        "char_equip_ids": torch.zeros((n, native.CHAR_EQUIP_SLOTS), dtype=torch.int32),
        "action_mask_f32": torch.zeros((n, native.ACTION_SPACE_SIZE), dtype=torch.float32),
        "next_actors": torch.zeros((n,), dtype=torch.uint8),
        "rewards": torch.zeros((n,), dtype=torch.float32),
        "dones": torch.zeros((n,), dtype=torch.uint8),
        "winners": torch.full((n,), 255, dtype=torch.uint8),
        "finished_rounds": torch.zeros((n,), dtype=torch.uint16),
        "finished_focus_seat": torch.full((n,), 255, dtype=torch.uint8),
        "cur_rounds": torch.zeros((n,), dtype=torch.uint16),
        "cur_hp_diff_p0": torch.zeros((n,), dtype=torch.int16),
        "cur_char_alive_bits": torch.zeros((n,), dtype=torch.uint8),
        "finished_hp_diff_p0": torch.zeros((n,), dtype=torch.int16),
        "finished_char_alive_bits": torch.zeros((n,), dtype=torch.uint8),
        "opp_hand_ids": torch.zeros((n, native.OPP_HAND_SLOTS), dtype=torch.int32),
        "my_deck_ids": torch.zeros((n, MY_DECK_SLOTS), dtype=torch.int32),
    }
    ptrs = native.StepBufPtrs(
        n,
        False,
        bufs["actor_obs"].data_ptr(),
        bufs["critic_priv"].data_ptr(),
        bufs["token_ids"].data_ptr(),
        bufs["char_equip_ids"].data_ptr(),
        bufs["action_mask_f32"].data_ptr(),
        bufs["next_actors"].data_ptr(),
        bufs["rewards"].data_ptr(),
        bufs["dones"].data_ptr(),
        bufs["winners"].data_ptr(),
        bufs["finished_rounds"].data_ptr(),
        bufs["finished_focus_seat"].data_ptr(),
        bufs["cur_rounds"].data_ptr(),
        bufs["cur_hp_diff_p0"].data_ptr(),
        bufs["cur_char_alive_bits"].data_ptr(),
        bufs["finished_hp_diff_p0"].data_ptr(),
        bufs["finished_char_alive_bits"].data_ptr(),
        bufs["opp_hand_ids"].data_ptr(),
        bufs["my_deck_ids"].data_ptr(),
    )
    env.encode_all_into_ptrs(ptrs)
    return bufs


class TestModelV9(unittest.TestCase):
    def test_gts_ir_parser_and_cycle_safe_gnn_aux_grads(self) -> None:
        ir = load_embedded_gts_ir()
        self.assertEqual(ir.v_act, 5440)
        self.assertEqual(ir.k_ops, 16)
        self.assertEqual(ir.k_nbr, 16)
        self.assertEqual(ir.num_vals, 4)
        self.assertEqual(float(ir.row_active[0].item()), 0.0)
        self.assertGreater(int((ir.row_active > 0).sum().item()), 4800)

        # Synthetic mutual 2-cycle (1 <-> 2) to prove cycle safety + zeroed PAD/tail rows
        enc = GtsIrNet(ir_data=ir, d_ir=96)
        self.assertLess(sum(p.numel() for p in enc.parameters()), 350_000)

        mutated_ir = ir
        mutated_ir.nbr_vid[1, 0] = 2
        mutated_ir.nbr_rel[1, 0] = 1
        mutated_ir.nbr_vid[2, 0] = 1
        mutated_ir.nbr_rel[2, 0] = 1
        enc.load_ir_data(mutated_ir)

        static_sem = torch.tensor(native.static_sem_v9_table(), dtype=torch.float32).view(
            native.VOCAB_SIZE, native.STATIC_SEM_DIM
        )
        raw_p, raw_c = native.gts_bus_v9_tables()
        bus_p = torch.tensor(raw_p, dtype=torch.float32).view(native.VOCAB_SIZE, 32)
        bus_c = torch.tensor(raw_c, dtype=torch.float32).view(native.VOCAB_SIZE, 32)

        enc.train()
        e_full, h_ir = enc(static_sem, ir_slot_dropout=0.1, return_hidden=True)
        self.assertEqual(tuple(e_full.shape), (native.VOCAB_SIZE, native.STATIC_SEM_DIM))
        self.assertTrue(bool(torch.isfinite(e_full).all().item()))
        self.assertEqual(float(e_full[0].abs().max().item()), 0.0)
        self.assertEqual(float(e_full[ir.v_act :].abs().max().item()), 0.0)

        enc.zero_grad()
        aux_loss = enc.compute_aux_loss(h_ir, static_sem, bus_p, bus_c)
        aux_loss.backward()
        self.assertIsNotNone(enc.edge_msg[0].weight.grad)
        self.assertGreater(float(enc.edge_msg[0].weight.grad.abs().sum().item()), 0.0)
        self.assertIsNone(enc.w_skip.weight.grad)

    def test_v9_base_and_v9_deep_forward_backward_real_batch(self) -> None:
        batch = _sample_real_v9_batch(8)
        for name, cfg in (
            ("v9_base", RetaimNetV9Config.v9_base(d_model=64, n_heads=4, attn_backend="math")),
            ("v9_deep", RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, attn_backend="math")),
        ):
            torch.manual_seed(42)
            model = RetaimNetV9(cfg).train()
            out_no_r0 = model.forward_all(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["critic_priv"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
                opp_hand_ids=batch["opp_hand_ids"],
                use_live_encoder=True,
                ir_slot_dropout=0.10,
                ppg_id_dropout=0.15,
                ppg_char_id_dropout=0.25,
                apply_deck_dropout=True,
            )
            self.assertIsNone(out_no_r0.r0_speed_pred)
            self.assertIsNone(out_no_r0.r0_first_ko_logits)
            self.assertIsNone(out_no_r0.r0_duel_oracle_logit)
            out = model.forward_all(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["critic_priv"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
                opp_hand_ids=batch["opp_hand_ids"],
                use_live_encoder=True,
                ir_slot_dropout=0.10,
                ppg_id_dropout=0.15,
                ppg_char_id_dropout=0.25,
                apply_deck_dropout=True,
                include_r0_heads=True,
            )
            self.assertTrue(bool(torch.isfinite(out.log_probs).all().item()), name)
            self.assertIsNotNone(out.ir_hidden)
            assert out.ir_hidden is not None and model.gts_encoder is not None
            ir_aux = model.gts_encoder.compute_aux_loss(
                out.ir_hidden, model.static_sem, model.bus_prod, model.bus_cons
            )
            loss = (
                out.log_probs.clamp_min(-20.0).mean()
                + out.v_oracle_logits.mean()
                + out.oracle_win_logit.mean()
                + out.oracle_win_iaac_logit.mean()
                + out.p_win_logit.mean()
                + out.belief_pred.mean()
                + (out.log_bf.mean() if out.log_bf is not None else 0.0)
                + out.aux_eor_hp.mean()
                + out.aux_eor_ko.mean()
                + out.aux_char_surv.mean()
                + out.nrs_pred.mean()
                + out.r0_speed_pred.mean()
                + out.r0_first_ko_logits.mean()
                + out.r0_duel_oracle_logit.mean()
                + ir_aux
            )
            model.zero_grad()
            loss.backward()

            self.assertGreater(float(model.gts_encoder.w_out.weight.grad.abs().sum().item()), 0.0, name)
            self.assertGreater(float(model.full_bus96.bus_out.weight.grad.abs().sum().item()), 0.0, name)
            self.assertGreater(float(model.r0_compiler.deck_out_proj.weight.grad.abs().sum().item()), 0.0, name)
            self.assertGreater(float(model.adt_mod_fused.weight.grad.abs().sum().item()), 0.0, name)
            self.assertGreater(float(model.critic_win_iaac.weight.grad.abs().sum().item()), 0.0, name)
            self.assertGreater(float(model.nrs_head.weight.grad.abs().sum().item()), 0.0, name)
            self.assertGreater(float(model.r0_speed_head.weight.grad.abs().sum().item()), 0.0, name)
            self.assertGreater(float(model.r0_first_ko_head.weight.grad.abs().sum().item()), 0.0, name)
            self.assertGreater(float(model.r0_duel_oracle_head.weight.grad.abs().sum().item()), 0.0, name)
            if cfg.use_block_attnres:
                assert model.block_attnres is not None
                self.assertGreater(float(model.block_attnres.depth_queries.grad.abs().sum().item()), 0.0, name)
                self.assertGreater(float(model.block_attnres.out_query.grad.abs().sum().item()), 0.0, name)

    def test_matchup_cache_parity_and_forward_consistency(self) -> None:
        torch.manual_seed(7)
        batch = _sample_real_v9_batch(4)
        cfg = RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, attn_backend="math")
        model = RetaimNetV9(cfg).eval()
        with torch.no_grad():
            cache = model.compile_matchup_from_dense(batch["token_ids"][:, :6], batch["my_deck_ids"])
            lp_u, v_u, bel_u = model.forward_search_with_belief(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
            )
            lp_c, v_c, bel_c = model.forward_search_with_belief(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["action_mask_f32"],
                matchup_cache=cache,
            )
            fs_lp, fs_v = model.forward_search(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
            )
            fr_lp, _, fr_pw = model.forward_rollout(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["critic_priv"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
            )
            fa = model.forward_all(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["critic_priv"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
            )
            self.assertLess((lp_u - lp_c).abs().max().item(), 1e-5)
            self.assertLess((v_u - v_c).abs().max().item(), 1e-5)
            self.assertLess((bel_u - bel_c).abs().max().item(), 1e-5)
            self.assertLess((fs_lp - lp_u).abs().max().item(), 1e-5)
            self.assertLess((fs_v - v_u).abs().max().item(), 1e-5)
            self.assertLess((fr_lp - lp_u).abs().max().item(), 1e-5)
            self.assertLess(((fr_pw * 2.0 - 1.0) - v_u).abs().max().item(), 1e-5)
            self.assertLess((fa.log_probs - lp_u).abs().max().item(), 1e-5)

    def test_zero_ppo_drift_and_hash_correlated_dropout(self) -> None:
        torch.manual_seed(11)
        batch = _sample_real_v9_batch(4)
        cfg = RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, attn_backend="math")
        model = RetaimNetV9(cfg)

        model.eval()
        with torch.no_grad():
            lp_eval, v_eval = model.forward_search(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
            )

        model.train()
        with torch.no_grad():
            out_ppo = model.forward_all(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["critic_priv"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
                use_live_encoder=False,
                ppg_id_dropout=0.0,
                ppg_char_id_dropout=0.0,
                apply_deck_dropout=False,
            )
        self.assertTrue(torch.equal(lp_eval, out_ppo.log_probs))
        self.assertTrue(torch.equal(v_eval, torch.sigmoid(out_ppo.p_win_logit) * 2.0 - 1.0))

        # Verify hash-correlated drop keeps same vocab_id synchronized across token/equip/deck
        from retaim_train.model_v9 import _hash_id_keep

        vid = torch.tensor([[300, 301, 302, 0]], dtype=torch.long)
        k1 = _hash_id_keep(vid, salt=1234, drop_prob=0.5)
        k2 = _hash_id_keep(vid.flip(-1), salt=1234, drop_prob=0.5).flip(-1)
        self.assertTrue(torch.equal(k1, k2))
        self.assertTrue(bool(k1[0, 3].item()))  # PAD 0 always kept

    def test_export_load_fail_closed_and_rebake_day0(self) -> None:
        torch.manual_seed(99)
        batch = _sample_real_v9_batch(4)
        cfg = RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, attn_backend="math")
        model = RetaimNetV9(cfg).eval()
        with torch.no_grad():
            orig_id_raw = model.id_emb.weight.clone()
            orig_lp, orig_v = model.forward_search(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["action_mask_f32"],
                my_deck_ids=batch["my_deck_ids"],
            )

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "v9.safetensors"
            sidecar_p = Path(td) / "v9.gts_encoder.safetensors"
            export_safetensors_v9(model, ckpt_p, cfg, bake_serving=True, sidecar_path=sidecar_p)

            with safe_open(str(ckpt_p), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                meta = dict(f.metadata() or {})
            self.assertIn("gts_sem.weight", keys)
            self.assertEqual(meta["id_emb_baked"], "true")
            for forbidden_prefix in (
                "gts_encoder.",
                "critic_opp_hand_",
                "critic_win_iaac.",
                "nrs_head.",
                "r0_speed_head.",
                "r0_first_ko_head.",
                "r0_duel_oracle_head.",
            ):
                self.assertFalse(any(k.startswith(forbidden_prefix) for k in keys), forbidden_prefix)

            # Reload serving checkpoint into fresh model (strict=False skips stripped training heads)
            reloaded = RetaimNetV9(cfg).eval()
            reloaded.load_from_safetensors_v9(ckpt_p, device="cpu", strict=False)
            self.assertTrue(
                torch.allclose(
                    reloaded.id_emb.weight, radial_soft_cap(orig_id_raw, cfg.id_soft_cap_radius), atol=1e-6
                )
            )
            with torch.no_grad():
                rel_lp, rel_v = reloaded.forward_search(
                    batch["actor_obs"],
                    batch["token_ids"],
                    batch["char_equip_ids"],
                    batch["action_mask_f32"],
                    my_deck_ids=batch["my_deck_ids"],
                )
            self.assertLess((orig_lp - rel_lp).abs().max().item(), 1e-5)
            self.assertLess((orig_v - rel_v).abs().max().item(), 1e-5)

            # Fail closed on tampered schema hash
            wrong_cfg = RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, attn_backend="math", n_layers=6)
            with self.assertRaises(ValueError):
                load_and_verify_safetensors_v9(ckpt_p, wrong_cfg)

            # Mutate row vid=10's first op_num + ir_row_hash in a copied gts_ir_tokens.bin
            raw = bytearray(bytes(native.gts_ir_tokens_bytes()))
            ir = parse_gts_ir_binary(bytes(raw))
            v = ir.v_act
            target_vid = 10
            op_nums_off = GTS_IR_HEADER_BYTES + v + v * ir.k_ops * 3 + v * ir.k_ops * 4
            num_slot_off = op_nums_off + target_vid * ir.k_ops * ir.num_vals * 4
            old_val = struct.unpack_from("<f", raw, num_slot_off)[0]
            struct.pack_into("<f", raw, num_slot_off, old_val + 9.0)
            hash_off = len(raw) - v * 8 + target_vid * 8
            old_h = struct.unpack_from("<Q", raw, hash_off)[0]
            struct.pack_into("<Q", raw, hash_off, old_h ^ 0x12345)
            mut_bin = Path(td) / "mut_gts_ir.bin"
            mut_bin.write_bytes(bytes(raw))

            out_p = Path(td) / "v9_rebaked.safetensors"
            stats = rebake_checkpoint(ckpt_p, sidecar_p, out_p, gts_ir_bin_path=mut_bin)
            self.assertEqual(stats["reset_changed_rows"], 1)
            self.assertEqual(stats["reset_new_rows"], 0)
            # Generous bound for slow shared 2-vCPU CI runners (typically ~25-60ms locally, ~315ms on CI).
            self.assertLess(stats["elapsed_ms"], 2000.0)

            with safe_open(str(ckpt_p), framework="pt", device="cpu") as f_old, safe_open(
                str(out_p), framework="pt", device="cpu"
            ) as f_new:
                emb_old = f_old.get_tensor("id_emb.weight")
                emb_new = f_new.get_tensor("id_emb.weight")
                sem_old = f_old.get_tensor("gts_sem.weight")
                sem_new = f_new.get_tensor("gts_sem.weight")
            self.assertEqual(float(emb_new[target_vid].abs().max().item()), 0.0)
            self.assertTrue(torch.equal(emb_old[target_vid + 1], emb_new[target_vid + 1]))
            self.assertGreater((sem_new[target_vid] - sem_old[target_vid]).abs().max().item(), 1e-6)

            # Fail closed on tampered header gts_ir_schema_hash
            bad_raw = bytearray(raw)
            struct.pack_into("<Q", bad_raw, 32, 0xDEADBEEF)
            bad_bin = Path(td) / "bad_gts_ir.bin"
            bad_bin.write_bytes(bytes(bad_raw))
            with self.assertRaises(ValueError):
                rebake_checkpoint(ckpt_p, sidecar_p, out_p, gts_ir_bin_path=bad_bin)

    def test_rebake_static_sem_only_no_gts_ir_net(self) -> None:
        torch.manual_seed(123)
        cfg = RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, attn_backend="math", use_gts_ir_net=False)
        model = RetaimNetV9(cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "v9_arm_b.safetensors"
            export_safetensors_v9(model, ckpt_p, cfg, bake_serving=True, sidecar_path=None)

            sem_orig = torch.tensor(native.static_sem_v9_table(), dtype=torch.float32).view(
                model.gts_sem.weight.shape
            )
            sem_mut = sem_orig.clone()
            target_vid = 10
            sem_mut[target_vid, 0] += 3.5
            mut_sem_p = Path(td) / "mut_static_sem.bin"
            mut_sem_p.write_bytes(sem_mut.numpy().tobytes())

            out_p = Path(td) / "v9_arm_b_rebaked.safetensors"
            stats = rebake_checkpoint(ckpt_p, None, out_p, static_sem_bin_path=mut_sem_p)
            self.assertEqual(stats["mode"], "static_sem_only")
            self.assertEqual(stats["reset_changed_rows"], 1)
            self.assertEqual(stats["reset_new_rows"], 0)
            self.assertLess(stats["elapsed_ms"], 500.0)

            with safe_open(str(ckpt_p), framework="pt", device="cpu") as f_old, safe_open(
                str(out_p), framework="pt", device="cpu"
            ) as f_new:
                emb_old = f_old.get_tensor("id_emb.weight")
                emb_new = f_new.get_tensor("id_emb.weight")
                sem_old = f_old.get_tensor("gts_sem.weight")
                sem_new = f_new.get_tensor("gts_sem.weight")
            self.assertEqual(float(emb_new[target_vid].abs().max().item()), 0.0)
            self.assertTrue(torch.equal(emb_old[target_vid + 1], emb_new[target_vid + 1]))
            self.assertTrue(torch.allclose(sem_new[target_vid], sem_mut[target_vid], atol=1e-6))
            self.assertTrue(torch.equal(sem_old[target_vid + 1], sem_new[target_vid + 1]))

    def test_v9_my_deck_ids_fail_closed_and_allow_empty_deck(self) -> None:
        torch.manual_seed(17)
        batch = _sample_real_v9_batch(2)
        cfg = RetaimNetV9Config.v9_base(
            d_model=32, n_heads=2, n_layers=2, attn_backend="math", use_gts_ir_net=False
        )
        model = RetaimNetV9(cfg).eval()
        with torch.no_grad():
            with self.assertRaises(ValueError):
                model.forward_search(
                    batch["actor_obs"],
                    batch["token_ids"],
                    batch["char_equip_ids"],
                    batch["action_mask_f32"],
                )
            with self.assertRaises(ValueError):
                model.forward_r0_aux(batch["token_ids"], None)
            with self.assertRaises(ValueError):
                model.compile_matchup_from_dense(batch["token_ids"][:, :6])
            with self.assertRaises(ValueError):
                model.compile_matchup(model.remap_dense_ids(batch["token_ids"][:, :6]), None)
            emp_cache = model.compile_matchup_from_dense(batch["token_ids"][:, :6], allow_empty_deck=True)
            lp_c, val_c = model.forward_search(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["action_mask_f32"],
                matchup_cache=emp_cache,
            )
            self.assertTrue(bool(torch.isfinite(lp_c).all().item()))
            self.assertTrue(bool(torch.isfinite(val_c).all().item()))
            lp, val = model.forward_search(
                batch["actor_obs"],
                batch["token_ids"],
                batch["char_equip_ids"],
                batch["action_mask_f32"],
                allow_empty_deck=True,
            )
            self.assertTrue(bool(torch.isfinite(lp).all().item()))
            self.assertTrue(bool(torch.isfinite(val).all().item()))
            r0_s, r0_k, r0_d = model.forward_r0_aux(
                batch["token_ids"], None, use_live_encoder=False, allow_empty_deck=True
            )
            self.assertTrue(bool(torch.isfinite(r0_s).all().item()))
            self.assertTrue(bool(torch.isfinite(r0_k).all().item()))
            self.assertTrue(bool(torch.isfinite(r0_d).all().item()))

    def test_rebake_noop_zero_drift_mode_mismatch_and_tampered_prefix_hash(self) -> None:
        torch.manual_seed(77)
        with tempfile.TemporaryDirectory() as td:
            # Arm A (use_gts_ir_net=True): no-op rebake must have exact 0.0 drift
            cfg_a = RetaimNetV9Config.v9_base(
                d_model=32, n_heads=2, n_layers=2, attn_backend="math", use_gts_ir_net=True
            )
            model_a = RetaimNetV9(cfg_a).eval()
            ckpt_a = Path(td) / "arm_a.safetensors"
            sidecar_a = Path(td) / "arm_a.gts_encoder.safetensors"
            out_a = Path(td) / "arm_a_noop.safetensors"
            export_safetensors_v9(model_a, ckpt_a, cfg_a, bake_serving=True, sidecar_path=sidecar_a)

            stats_a = rebake_checkpoint(ckpt_a, sidecar_a, out_a)
            self.assertEqual(stats_a["reset_changed_rows"], 0)
            self.assertEqual(stats_a["reset_new_rows"], 0)
            active_len = stats_a["vocab_active_len"]
            with safe_open(str(ckpt_a), framework="pt", device="cpu") as f_old, safe_open(
                str(out_a), framework="pt", device="cpu"
            ) as f_new:
                emb_old_a = f_old.get_tensor("id_emb.weight")
                emb_new_a = f_new.get_tensor("id_emb.weight")
                self.assertEqual(
                    float((f_new.get_tensor("gts_sem.weight") - f_old.get_tensor("gts_sem.weight")).abs().max().item()),
                    0.0,
                )
                self.assertEqual(
                    float((emb_new_a[:active_len] - emb_old_a[:active_len]).abs().max().item()),
                    0.0,
                )
                self.assertEqual(float(emb_new_a[active_len:].abs().max().item()), 0.0)

            # Mode mismatch: --static-sem-only must reject Arm A (use_gts_ir_net=True)
            with self.assertRaises(ValueError):
                rebake_checkpoint(ckpt_a, None, Path(td) / "bad_a.safetensors")

            # Arm B (use_gts_ir_net=False): no-op rebake must have exact 0.0 drift
            cfg_b = RetaimNetV9Config.v9_base(
                d_model=32, n_heads=2, n_layers=2, attn_backend="math", use_gts_ir_net=False
            )
            model_b = RetaimNetV9(cfg_b).eval()
            ckpt_b = Path(td) / "arm_b.safetensors"
            out_b = Path(td) / "arm_b_noop.safetensors"
            export_safetensors_v9(model_b, ckpt_b, cfg_b, bake_serving=True, sidecar_path=None)

            stats_b = rebake_checkpoint(ckpt_b, None, out_b)
            self.assertEqual(stats_b["reset_changed_rows"], 0)
            self.assertEqual(stats_b["reset_new_rows"], 0)
            with safe_open(str(ckpt_b), framework="pt", device="cpu") as f_old, safe_open(
                str(out_b), framework="pt", device="cpu"
            ) as f_new:
                emb_old_b = f_old.get_tensor("id_emb.weight")
                emb_new_b = f_new.get_tensor("id_emb.weight")
                self.assertEqual(
                    float((f_new.get_tensor("gts_sem.weight") - f_old.get_tensor("gts_sem.weight")).abs().max().item()),
                    0.0,
                )
                self.assertEqual(
                    float((emb_new_b[:active_len] - emb_old_b[:active_len]).abs().max().item()),
                    0.0,
                )
                self.assertEqual(float(emb_new_b[active_len:].abs().max().item()), 0.0)

            # Mode mismatch: --sidecar must reject Arm B (use_gts_ir_net=False)
            with self.assertRaises(ValueError):
                rebake_checkpoint(ckpt_b, sidecar_a, Path(td) / "bad_b.safetensors")

            # External --gts-ir-bin with tampered vocab_prefix_hash (header byte offset 40) must fail closed
            raw = bytearray(bytes(native.gts_ir_tokens_bytes()))
            old_ph = struct.unpack_from("<Q", raw, 40)[0]
            struct.pack_into("<Q", raw, 40, old_ph ^ 0x5A5A5A5A)
            bad_ph_bin = Path(td) / "bad_ph.bin"
            bad_ph_bin.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                rebake_checkpoint(ckpt_b, None, Path(td) / "bad_ph_out.safetensors", gts_ir_bin_path=bad_ph_bin)

    def test_rebake_sidecar_agreement_and_append_only_growth(self) -> None:
        import json

        from rebake_gts_ir import _fnv1a64_vocab_registry_hashes
        from safetensors.torch import save_file as st_save_file

        torch.manual_seed(88)
        with tempfile.TemporaryDirectory() as td:
            # 1. --sidecar must reject ckpt_meta vs sidecar_meta mismatch on vocab_prefix_hash / vocab_active_len
            cfg_a = RetaimNetV9Config.v9_base(
                d_model=32, n_heads=2, n_layers=2, attn_backend="math", use_gts_ir_net=True
            )
            model_a = RetaimNetV9(cfg_a).eval()
            ckpt_a = Path(td) / "arm_a.safetensors"
            sidecar_a = Path(td) / "arm_a.gts_encoder.safetensors"
            export_safetensors_v9(model_a, ckpt_a, cfg_a, bake_serving=True, sidecar_path=sidecar_a)
            with safe_open(str(ckpt_a), framework="pt", device="cpu") as f:
                meta_a = dict(f.metadata() or {})
                tens_a = {k: f.get_tensor(k).clone() for k in f.keys()}  # noqa: SIM118

            for bad_k, bad_v in (("vocab_prefix_hash", "0xdeadbeefcafebabe"), ("vocab_active_len", "1234")):
                tampered_p = Path(td) / f"tampered_{bad_k}.safetensors"
                m_bad = dict(meta_a)
                m_bad[bad_k] = bad_v
                st_save_file(tens_a, str(tampered_p), metadata=m_bad)
                with self.assertRaises(ValueError):
                    rebake_checkpoint(tampered_p, sidecar_a, Path(td) / f"out_{bad_k}.safetensors")

            # 2. Native append-only growth: old_active_len=4890 -> new=4898
            cfg_b = RetaimNetV9Config.v9_base(
                d_model=32, n_heads=2, n_layers=2, attn_backend="math", use_gts_ir_net=False
            )
            model_b = RetaimNetV9(cfg_b).eval()
            ckpt_b = Path(td) / "arm_b.safetensors"
            export_safetensors_v9(model_b, ckpt_b, cfg_b, bake_serving=True, sidecar_path=None)
            with safe_open(str(ckpt_b), framework="pt", device="cpu") as f:
                meta_b = dict(f.metadata() or {})
                tens_b = {k: f.get_tensor(k).clone() for k in f.keys()}  # noqa: SIM118

            cur_prefix = int(native.VOCAB_ACTIVE_LEN)
            cur_len = cur_prefix + 1
            old_len = 4890
            old_ph = f"{int(native.vocab_prefix_hash(old_len - 1)):#018x}"
            old_tb = f"{int(native.compute_threat_bucket_prefix_hash_py(old_len - 1)):#018x}"
            meta_old = dict(meta_b)
            meta_old["vocab_active_len"] = str(old_len)
            meta_old["vocab_prefix_hash"] = old_ph
            meta_old["threat_bucket_prefix_hash"] = old_tb
            ckpt_old = Path(td) / "arm_b_4890.safetensors"
            st_save_file(tens_b, str(ckpt_old), metadata=meta_old)

            out_grow = Path(td) / f"arm_b_{cur_len}.safetensors"
            stats_g = rebake_checkpoint(ckpt_old, None, out_grow)
            self.assertEqual(stats_g["reset_new_rows"], cur_len - old_len)
            self.assertEqual(stats_g["vocab_active_len"], cur_len)
            with safe_open(str(ckpt_old), framework="pt", device="cpu") as fo, safe_open(
                str(out_grow), framework="pt", device="cpu"
            ) as fn:
                eo = fo.get_tensor("id_emb.weight")
                en = fn.get_tensor("id_emb.weight")
                self.assertEqual(float((en[1:old_len] - eo[1:old_len]).abs().max().item()), 0.0)
                self.assertEqual(float(en[old_len:].abs().max().item()), 0.0)

            # 3. External v7.4.0 append-only growth (cur_len -> cur_len + 1)
            next_vid = cur_prefix + 1
            ext_active_len = next_vid + 1
            reg_src = REPO_ROOT / "vocab_registry.json"
            reg = json.loads(reg_src.read_text(encoding="utf-8"))
            reg["entries"]["e:999999"] = next_vid
            reg["next_id"] = ext_active_len
            ext_reg = Path(td) / "v74_vocab.json"
            ext_reg.write_text(json.dumps(reg), encoding="utf-8")
            ext_full, _, ext_new_ph = _fnv1a64_vocab_registry_hashes(
                reg["entries"], cur_prefix, next_vid
            )

            raw = bytearray(bytes(native.gts_ir_tokens_bytes()))
            struct.pack_into("<I", raw, 16, ext_active_len)
            struct.pack_into("<Q", raw, 40, int(ext_new_ph, 16))
            struct.pack_into("<Q", raw, 48, int(ext_full, 16))
            ext_bin = Path(td) / "v74_gts_ir.bin"
            ext_bin.write_bytes(bytes(raw))

            new_tb_hex = "0x1111222233334444"
            new_bus_hex = "0x5555666677778888"

            # Must fail closed without explicit updated hashes (never leave stale v7.3.0 hashes)
            with self.assertRaises(ValueError):
                rebake_checkpoint(
                    ckpt_b, None, Path(td) / "ext_stale.safetensors",
                    gts_ir_bin_path=ext_bin, vocab_registry_path=ext_reg,
                )

            # Must fail closed on tampered header vocab_prefix_hash even with explicit hashes
            bad_ext = bytearray(raw)
            struct.pack_into("<Q", bad_ext, 40, int(ext_new_ph, 16) ^ 0x1234)
            bad_ext_bin = Path(td) / "v74_bad_ph.bin"
            bad_ext_bin.write_bytes(bytes(bad_ext))
            with self.assertRaises(ValueError):
                rebake_checkpoint(
                    ckpt_b, None, Path(td) / "ext_bad_ph.safetensors",
                    gts_ir_bin_path=bad_ext_bin, vocab_registry_path=ext_reg,
                    threat_bucket_prefix_hash=new_tb_hex, gts_bus_prefix_hash=new_bus_hex,
                )

            # Succeeds with matching vocab_registry.json and explicit updated hashes
            ext_out = Path(td) / "ext_ok.safetensors"
            stats_ext = rebake_checkpoint(
                ckpt_b, None, ext_out,
                gts_ir_bin_path=ext_bin, vocab_registry_path=ext_reg,
                threat_bucket_prefix_hash=new_tb_hex, gts_bus_prefix_hash=new_bus_hex,
            )
            self.assertEqual(stats_ext["reset_new_rows"], 1)
            self.assertEqual(stats_ext["vocab_active_len"], ext_active_len)
            with safe_open(str(ext_out), framework="pt", device="cpu") as fext:
                mext = dict(fext.metadata() or {})
                en_ext = fext.get_tensor("id_emb.weight")
            self.assertEqual(mext["vocab_active_len"], str(ext_active_len))
            self.assertEqual(mext["vocab_hash"], ext_full)
            self.assertEqual(mext["vocab_prefix_hash"], ext_new_ph)
            self.assertEqual(mext["threat_bucket_prefix_hash"], new_tb_hex)
            self.assertEqual(mext["gts_bus_prefix_hash"], new_bus_hex)
            self.assertEqual(float(en_ext[next_vid:].abs().max().item()), 0.0)


class TestExp112StripDownToggles(unittest.TestCase):
    def _arm_cfgs(self) -> dict[str, RetaimNetV9Config]:
        base = {
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 4,
            "r0_d_model": 32,
            "r0_n_heads": 2,
            "r0_n_layers": 1,
            "attn_backend": "math",
            "use_gts_ir_net": False,
            "use_block_attnres": False,
        }
        return {
            "A_full": RetaimNetV9Config(**base),
            "B_stripped": RetaimNetV9Config(
                **base,
                use_sheaf_equip=False,
                use_full_bus96=False,
                use_r0_deck_compiler=False,
                use_simple_deck_pool=True,
                use_adt_modes=False,
            ),
            "C_iso96": RetaimNetV9Config(
                **base,
                use_sheaf_equip=False,
                use_full_bus96=False,
                use_r0_deck_compiler=False,
                use_simple_deck_pool=True,
                use_adt_modes=False,
                use_isotropic_96=True,
            ),
        }

    def test_default_v9_metadata_omits_exp112_keys(self) -> None:
        meta = RetaimNetV9Config.v9_fast_val().metadata_dict()
        for k in ("use_sheaf_equip", "use_simple_deck_pool", "use_isotropic_96"):
            self.assertNotIn(k, meta)

    def test_invalid_r0_and_simple_deck_pool_combo_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetaimNetV9(
                RetaimNetV9Config.v9_fast_val(
                    d_model=64,
                    n_heads=4,
                    n_layers=2,
                    use_gts_ir_net=False,
                    use_r0_deck_compiler=True,
                    use_simple_deck_pool=True,
                )
            )

    def test_three_arms_forward_backward_soap_and_roundtrip(self) -> None:
        from retaim_train.cuda_arena import load_eval_net
        from retaim_train.sliced_muon import build_sliced_muon_param_groups, sliced_muon_coverage
        from retaim_train.sliced_soap import SlicedSOAP

        batch = _sample_real_v9_batch(n=4)
        for arm_name, cfg in self._arm_cfgs().items():
            with self.subTest(arm=arm_name):
                torch.manual_seed(17)
                net = RetaimNetV9(cfg).train()
                out = net.forward_all(
                    batch["actor_obs"],
                    batch["token_ids"],
                    batch["char_equip_ids"],
                    batch["critic_priv"],
                    batch["action_mask_f32"],
                    my_deck_ids=batch["my_deck_ids"],
                    opp_hand_ids=batch["opp_hand_ids"],
                    include_r0_heads=cfg.use_r0_deck_compiler,
                )
                loss = (
                    out.log_probs.mean()
                    + out.v_oracle_logits.mean()
                    + out.oracle_win_logit.mean()
                    + out.oracle_win_iaac_logit.mean()
                    + out.p_win_logit.mean()
                    + out.belief_pred.mean()
                    + out.belief_static.mean()
                    + out.aux_eor_hp.mean()
                    + out.aux_eor_ko.mean()
                    + out.aux_char_surv.mean()
                    + out.nrs_pred.mean()
                    + (out.mode_probs.mean() if out.mode_probs is not None else 0.0)
                    + (out.r0_speed_pred.mean() if out.r0_speed_pred is not None else 0.0)
                    + (out.r0_first_ko_logits.mean() if out.r0_first_ko_logits is not None else 0.0)
                    + (out.r0_duel_oracle_logit.mean() if out.r0_duel_oracle_logit is not None else 0.0)
                )
                loss.backward()
                self.assertTrue(torch.isfinite(loss))

                # Every trainable param in Arm C must receive a finite gradient (zero unused trunk params)
                for pname, p in net.named_parameters():
                    if not p.requires_grad:
                        continue
                    if arm_name == "C_iso96" and pname.startswith(
                        (
                            "cross_kv",
                            "ptr_ctx_",
                            "sheaf_equip",
                            "full_bus96",
                            "r0_compiler",
                            "r0_speed_head",
                            "r0_first_ko_head",
                            "r0_duel_oracle_head",
                            "adt_",
                        )
                    ):
                        self.fail(f"unexpected parameter {pname} present in {arm_name}")
                    if arm_name in ("B_stripped", "C_iso96") and p.grad is None:
                        self.fail(f"parameter {pname} received no gradient in {arm_name}")
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite grad in {pname}")

                # SlicedSOAP routing & step parity
                muon_grps, adamw_grps = build_sliced_muon_param_groups(net, lr=1e-3, weight_decay=0.0)
                cov = sliced_muon_coverage(net, muon_grps)
                self.assertGreater(cov["muon_params"], 0)
                if arm_name == "C_iso96":
                    self.assertEqual(cov["slice_tensor_counts"].get(3), cfg.n_layers)
                    self.assertNotIn(2, cov["slice_tensor_counts"])
                    muon_ids = {id(p) for g in muon_grps for p in g["params"]}
                    self.assertNotIn(id(net.char_equip_fc.weight), muon_ids)  # type: ignore[union-attr]
                    self.assertNotIn(id(net.deck_simple_fc.weight), muon_ids)  # type: ignore[union-attr]
                    for blk in net.blocks:
                        self.assertIn(id(blk.qkv.weight), muon_ids)  # type: ignore[union-attr]
                        self.assertIn(id(blk.o_proj.weight), muon_ids)  # type: ignore[union-attr]
                        self.assertIn(id(blk.relu_fc1.weight), muon_ids)  # type: ignore[union-attr]
                        self.assertIn(id(blk.relu_fc2.weight), muon_ids)  # type: ignore[union-attr]
                soap = SlicedSOAP(muon_grps, lr=1e-3, precondition_frequency=1)
                soap.step()
                if adamw_grps:
                    adam = torch.optim.AdamW(adamw_grps, lr=1e-3)
                    adam.step()

                # Eval forward methods + compile_matchup cache equivalence
                net.eval()
                with torch.no_grad():
                    lp_u, v_u = net.forward_search(
                        batch["actor_obs"],
                        batch["token_ids"],
                        batch["char_equip_ids"],
                        batch["action_mask_f32"],
                        my_deck_ids=batch["my_deck_ids"],
                    )
                    cache = net.compile_matchup_from_dense(
                        batch["token_ids"][:, :6], batch["my_deck_ids"]
                    )
                    lp_c, v_c = net.forward_search(
                        batch["actor_obs"],
                        batch["token_ids"],
                        batch["char_equip_ids"],
                        batch["action_mask_f32"],
                        matchup_cache=cache,
                    )
                    self.assertTrue(torch.allclose(lp_u, lp_c, atol=1e-5))
                    self.assertTrue(torch.allclose(v_u, v_c, atol=1e-5))
                    net.forward_rollout(
                        batch["actor_obs"],
                        batch["token_ids"],
                        batch["char_equip_ids"],
                        batch["critic_priv"],
                        batch["action_mask_f32"],
                        my_deck_ids=batch["my_deck_ids"],
                    )
                    net.forward_bootstrap(
                        batch["actor_obs"],
                        batch["token_ids"],
                        batch["char_equip_ids"],
                        batch["critic_priv"],
                        my_deck_ids=batch["my_deck_ids"],
                    )

                # Export + load_eval_net roundtrip + fail-closed mismatch checks
                with tempfile.TemporaryDirectory(prefix=f"retaim_exp112_{arm_name}_") as td:
                    ckpt = Path(td) / "model.safetensors"
                    export_safetensors_v9(net, ckpt, cfg, bake_serving=True)
                    reloaded, _ = load_eval_net(ckpt, torch.device("cpu"), attn_backend="math")
                    self.assertIsInstance(reloaded, RetaimNetV9)
                    assert isinstance(reloaded, RetaimNetV9)
                    self.assertEqual(reloaded.cfg.use_sheaf_equip, cfg.use_sheaf_equip)
                    self.assertEqual(reloaded.cfg.use_simple_deck_pool, cfg.use_simple_deck_pool)
                    self.assertEqual(reloaded.cfg.use_isotropic_96, cfg.use_isotropic_96)
                    with torch.no_grad():
                        lp_r, v_r = reloaded.forward_search(
                            batch["actor_obs"],
                            batch["token_ids"],
                            batch["char_equip_ids"],
                            batch["action_mask_f32"],
                            my_deck_ids=batch["my_deck_ids"],
                        )
                    self.assertTrue(torch.allclose(lp_u, lp_r, atol=1e-4))
                    self.assertTrue(torch.allclose(v_u, v_r, atol=1e-4))

                    # Flip each Exp 11.2 flag and verify fail-closed metadata rejection
                    for bad_field, bad_val in (
                        ("use_sheaf_equip", not cfg.use_sheaf_equip),
                        ("use_simple_deck_pool", not cfg.use_simple_deck_pool),
                        ("use_isotropic_96", not cfg.use_isotropic_96),
                    ):
                        bad_cfg = RetaimNetV9Config(
                            **{**cfg.__dict__, bad_field: bad_val}
                        )
                        with self.assertRaises(ValueError):
                            load_and_verify_safetensors_v9(ckpt, bad_cfg, strict_meta=True)

    def test_peri_ln_init_wd_routing_and_backward_compat(self) -> None:
        import math

        from retaim_train.cuda_arena import load_eval_net
        from retaim_train.train import TrainConfig, build_optimizers

        # 1. Default use_peri_ln=False must omit metadata key and post_norm params.
        cfg_off = RetaimNetV9Config.v9_deep(
            d_model=64,
            n_heads=4,
            n_layers=8,
            use_gts_ir_net=False,
            use_block_attnres=False,
            use_full_bus96=False,
            use_r0_deck_compiler=False,
            use_adt_modes=False,
            use_sheaf_equip=False,
            use_simple_deck_pool=True,
            attn_backend="math",
        )
        net_off = RetaimNetV9(cfg_off)
        self.assertNotIn("use_peri_ln", cfg_off.metadata_dict())
        self.assertFalse(any("post_norm" in k for k in net_off.state_dict()))

        # 2. L=8 (3C+4S+8F=15 sublayers) and L=4 (2C+2S+4F=8 sublayers) init scales.
        for n_layers, expected_nsub in ((8, 15), (4, 8)):
            cfg_on = RetaimNetV9Config(
                **{**cfg_off.__dict__, "n_layers": n_layers, "use_peri_ln": True}
            )
            net_on = RetaimNetV9(cfg_on)
            self.assertEqual(cfg_on.metadata_dict().get("use_peri_ln"), "true")
            expected_scale = 1.0 / math.sqrt(expected_nsub)
            post_norm_params = [
                (n, p) for n, p in net_on.named_parameters() if "post_norm" in n
            ]
            self.assertEqual(len(post_norm_params), expected_nsub)
            for name, p in post_norm_params:
                self.assertTrue(
                    torch.allclose(p.detach(), torch.full_like(p, expected_scale), atol=1e-6),
                    name,
                )

            if n_layers == 4:
                tcfg = TrainConfig(
                    arch="v9",
                    d_model=64,
                    n_heads=4,
                    n_layers=4,
                    optimizer="sliced-soap",
                    weight_decay=0.01,
                    use_peri_ln=True,
                )
                opts, trunk_2d = build_optimizers(net_on, tcfg, torch.device("cpu"))
                trunk_ids = {id(p) for p in trunk_2d}
                decay_ids = set()
                nodecay_ids = set()
                for opt in opts:
                    for pg in opt.param_groups:
                        wd = float(pg.get("weight_decay", 0.0))
                        for p in pg["params"]:
                            if wd > 0.0:
                                decay_ids.add(id(p))
                            else:
                                nodecay_ids.add(id(p))
                for name, p in post_norm_params:
                    self.assertNotIn(id(p), trunk_ids, name)
                    self.assertIn(id(p), decay_ids, f"{name} must receive weight decay")
                    self.assertNotIn(id(p), nodecay_ids, name)

                batch = _sample_real_v9_batch(4)
                rms = net_on.eval().measure_trunk_rms(
                    batch["actor_obs"],
                    batch["token_ids"],
                    batch["char_equip_ids"],
                    my_deck_ids=batch["my_deck_ids"],
                )
                self.assertTrue(math.isfinite(rms) and rms > 0.0)
                with tempfile.TemporaryDirectory(prefix="retaim_peri_ln_") as td:
                    ckpt = Path(td) / "model.safetensors"
                    export_safetensors_v9(net_on, ckpt, cfg_on, bake_serving=True)
                    reloaded, _ = load_eval_net(ckpt, torch.device("cpu"), attn_backend="math")
                    self.assertIsInstance(reloaded, RetaimNetV9)
                    assert isinstance(reloaded, RetaimNetV9)
                    self.assertTrue(reloaded.cfg.use_peri_ln)
                    with self.assertRaises(ValueError):
                        load_and_verify_safetensors_v9(ckpt, RetaimNetV9Config(**{**cfg_on.__dict__, "use_peri_ln": False}), strict_meta=True)

    def test_blackwell_v11_deep_preset_matches_empirical_ledger(self) -> None:
        from retaim_train.train import preset_config

        cfg = preset_config("blackwell-v11-deep")
        self.assertEqual(cfg.arch, "v9")
        self.assertEqual((cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.ffn_mult), (384, 6, 8, 2))
        self.assertEqual(cfg.total_updates, 10300)
        self.assertFalse(cfg.use_sheaf_equip)
        self.assertFalse(cfg.use_full_bus96)
        self.assertFalse(cfg.use_r0_deck_compiler)
        self.assertFalse(cfg.use_adt_modes)
        self.assertTrue(cfg.use_simple_deck_pool)
        self.assertFalse(cfg.use_isotropic_96)
        self.assertFalse(cfg.use_peri_ln)
        self.assertFalse(cfg.use_gts_ir_net)
        self.assertFalse(cfg.use_block_attnres)
        self.assertTrue(cfg.sp_only_value_loss)
        self.assertFalse(cfg.use_iaac_pwin_teacher)
        self.assertFalse(cfg.stratify_adv_by_sp)
        self.assertEqual(cfg.schema_version, 9)
        self.assertFalse(cfg.use_v10_bus_tables)
        self.assertTrue(cfg.ppg_deferred_anchor)
        self.assertTrue(cfg.preserve_bc_on_kl_stop)
        self.assertTrue(cfg.resume_continuous_hp_shaping)
        self.assertTrue(cfg.pfsp_fp32_snapshots)
        self.assertEqual(cfg.id_dropout, 0.0)
        self.assertEqual(cfg.optimizer, "sliced-soap")
        self.assertEqual(cfg.ppg_every, 4)
        self.assertEqual(cfg.r0_aux_coef, 0.0)
        self.assertEqual(cfg.lr_schedule, "wsd")


if __name__ == "__main__":
    unittest.main()
