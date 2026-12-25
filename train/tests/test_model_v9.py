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


if __name__ == "__main__":
    unittest.main()
