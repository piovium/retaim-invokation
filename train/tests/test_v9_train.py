# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for M2.3b (`v9` training loop, checkpoint/resume, `export_golden_v9`, `forge_v9`)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import torch

from retaim_train import _retaim_native as native
from retaim_train.cuda_arena import load_eval_net, measure_on_policy_1ply_markout
from retaim_train.eval import evaluate_pool
from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
    PRIVILEGED_DIM,
)
from retaim_train.model_v9 import (
    MY_DECK_SLOTS,
    RetaimNetV9,
    RetaimNetV9Config,
    invert_radial_soft_cap,
    radial_soft_cap,
)
from retaim_train.sliced_muon import build_sliced_muon_param_groups
from retaim_train.train import (
    TrainConfig,
    _compute_next_round_nrs_targets,
    _compute_ppo_loss,
    alloc_step_host_buf,
    build_optimizers,
    parse_v9_slice_probs,
    preset_config,
    run_training,
    validate_train_cfg,
)
from retaim_train.verify_parity import collect_diverse_states_v9, export_golden_v9

REPO_ROOT = Path(__file__).resolve().parents[2]
META_TOML = REPO_ROOT / "decks" / "meta.toml"
SCRIPTS_DIR = REPO_ROOT / "train" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import forge_v9
import rebake_gts_ir


class TestV9Train(unittest.TestCase):
    def test_v9_presets_and_optimizer_routing(self) -> None:
        p_fast = preset_config("blackwell-v9-fast")
        p_base = preset_config("blackwell-v9-base")
        p_deep = preset_config("blackwell-v9-deep")
        self.assertEqual((p_fast.arch, p_fast.d_model, p_fast.n_layers, p_fast.total_updates), ("v9", 256, 4, 800))
        self.assertEqual((p_base.arch, p_base.d_model, p_base.n_layers, p_base.use_block_attnres), ("v9", 384, 6, False))
        self.assertEqual((p_deep.arch, p_deep.d_model, p_deep.n_layers, p_deep.use_block_attnres), ("v9", 384, 8, False))
        self.assertEqual((p_fast.minibatch_size, p_fast.grad_accum), (16384, 1))
        self.assertEqual((p_base.minibatch_size, p_base.grad_accum), (16384, 1))
        self.assertEqual((p_deep.minibatch_size, p_deep.grad_accum), (16384, 1))
        for p in (p_fast, p_base, p_deep):
            self.assertEqual(p.optimizer, "sliced-soap")
            self.assertEqual(p.soap_freq, 20)
            self.assertEqual(p.id_dropout, 0.0)
            self.assertFalse(p.use_gts_ir_net)
            self.assertEqual(p.ppg_ir_slot_dropout, 0.0)
            self.assertEqual(p.ppg_id_dropout, 0.30)
            self.assertEqual(p.ppg_char_id_dropout, 0.15)
            self.assertEqual(p.id_emb_wd, 0.08)
            self.assertEqual(p.id_soft_cap_radius, 1.5)
            self.assertTrue(p.v9_curriculum)
            self.assertEqual(p.lethal_mine_cap, 64)
            self.assertEqual(p.ppg_every, 4)
            self.assertTrue(p.use_critic_opp_hand)
            self.assertTrue(p.deferred_mc_value)

        cfg = RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, n_layers=8, r0_d_model=64, r0_n_heads=4)
        model = RetaimNetV9(cfg)
        muon_groups, _ = build_sliced_muon_param_groups(model, lr=1e-3)
        muon_names = {
            n for n, p in model.named_parameters() if any(p is mp for grp in muon_groups for mp in grp["params"])
        }
        # Trunk/R0/Bus/Sheaf kept in SlicedSOAP
        self.assertTrue(any(n.startswith("full_bus96.bus_in") for n in muon_names))
        self.assertTrue(any(n.startswith("full_bus96.bus_out") for n in muon_names))
        self.assertTrue(any(n.startswith("sheaf_equip.w_r") for n in muon_names))
        self.assertTrue(any("deck_kv_proj" in n for n in muon_names))
        # Excluded non-SOAP modules
        self.assertFalse(any(n.startswith("gts_encoder.") for n in muon_names))
        self.assertFalse(any(n.startswith("gts_sem.") for n in muon_names))
        self.assertFalse(any(n.startswith("block_attnres.") for n in muon_names))
        self.assertFalse(any("bus_gate" in n or "bus_prio_proj" in n for n in muon_names))
        self.assertFalse(any("adt_mode_router" in n or "adt_mod_fused" in n for n in muon_names))
        self.assertFalse(any("nrs_head" in n or "r0_speed_head" in n or "r0_duel_oracle_head" in n for n in muon_names))

        tcfg = TrainConfig(
            arch="v9",
            optimizer="sliced-soap",
            d_model=64,
            n_heads=4,
            n_layers=8,
            lr=1e-3,
            soap_freq=20,
            id_emb_wd=0.08,
            gts_encoder_lr_scale=0.5,
        )
        opts, _ = build_optimizers(model, tcfg, torch.device("cpu"))
        self.assertEqual(len(opts), 2)
        self.assertEqual(type(opts[0]).__name__, "SlicedSOAP")
        self.assertEqual(opts[0].defaults["max_precond_dim"], 64)
        adam_groups = opts[1].param_groups
        self.assertTrue(any(abs(g.get("lr_scale", 1.0) - 0.5) < 1e-9 for g in adam_groups))
        self.assertTrue(any(abs(g.get("weight_decay", 0.0) - 0.08) < 1e-9 for g in adam_groups))

    def test_v9_stage2_curriculum_validation(self) -> None:
        self.assertEqual(parse_v9_slice_probs("0.30,0.05,0.45,0.20"), (0.30, 0.05, 0.45, 0.20))
        for bad in ("0.5,0.5", "0.30,,0.05,0.45,0.20", "0,0,0,0", "-0.1,0.5,0.3,0.3", "nan,0.5,0.3,0.2"):
            with self.assertRaises(ValueError):
                parse_v9_slice_probs(bad)
        cfg = TrainConfig(
            arch="v9",
            v9_curriculum=True,
            v9_slice_probs=(0.30, 0.05, 0.45, 0.20),
            v9_sharp_mirror_prob=0.25,
        )
        validate_train_cfg(cfg)
        for bad_mirror in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                validate_train_cfg(TrainConfig(arch="v9", v9_sharp_mirror_prob=bad_mirror))
        with self.assertRaises(ValueError):
            validate_train_cfg(TrainConfig(arch="v9", v9_slice_probs=(0.0, 0.0, 0.0, 0.0)))

    def test_v9_cpu_train_resume_and_eval_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_v9_train_") as td:
            stem = str(Path(td) / "v9_smoke")
            cfg = TrainConfig(
                preset="cpu",
                arch="v9",
                num_envs=8,
                rollout_steps=8,
                total_updates=2,
                minibatch_size=32,
                ppo_epochs=1,
                ppg_every=2,
                d_model=64,
                n_heads=4,
                n_layers=4,
                use_block_attnres=True,
                attnres_groups=2,
                compile_mode="none",
                precision="f32",
                optimizer="sliced-soap",
                soap_freq=20,
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                v9_curriculum=True,
                lethal_mine_cap=16,
                pfsp_pool_size=2,
                pfsp_snapshot_every=1,
                eval_every=0,
                save_every=2,
                log_every=1,
                save_path=stem,
                decks_path=str(META_TOML),
                seed=7,
            )
            run_training(cfg)

            self.assertTrue(Path(f"{stem}.safetensors").exists())
            self.assertTrue(Path(f"{stem}.train_weights.safetensors").exists())
            self.assertTrue(Path(f"{stem}.gts_encoder.safetensors").exists())
            self.assertTrue(Path(f"{stem}.ema.safetensors").exists())
            self.assertTrue(Path(f"{stem}.ema.gts_encoder.safetensors").exists())
            self.assertTrue(Path(f"{stem}.state.json").exists())

            st = json.loads(Path(f"{stem}.state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["update"], 2)

            # Verify serving load in `cuda_arena` + `eval` + `measure_on_policy_1ply_markout`
            eval_net, arch = load_eval_net(f"{stem}.safetensors", torch.device("cpu"))
            self.assertIn("v9", arch)
            self.assertIsInstance(eval_net, RetaimNetV9)
            wr = evaluate_pool(eval_net, torch.device("cpu"), str(META_TOML), "meta", 4, False, 0, None)
            self.assertTrue(0.0 <= wr <= 1.0)
            qv = measure_on_policy_1ply_markout(
                eval_net, torch.device("cpu"), str(META_TOML), num_roots=4, seed=9, amp_dtype=None, warmup_steps=2, top_k=2
            )
            self.assertTrue(qv is None or (-2.0 <= qv <= 2.0))

            # Resume for 1 additional update from `.train_weights.safetensors`
            cfg_res = TrainConfig(
                **{
                    **cfg.__dict__,
                    "resume_path": stem,
                    "target_updates": 3,
                    "total_updates": 1,
                    "save_every": 1,
                }
            )
            run_training(cfg_res)
            st2 = json.loads(Path(f"{stem}.state.json").read_text(encoding="utf-8"))
            self.assertEqual(st2["update"], 3)

    def test_export_golden_v9_base_and_deep(self) -> None:
        states = collect_diverse_states_v9(4, num_synthetic=2)
        with tempfile.TemporaryDirectory(prefix="retaim_v9_gold_") as td:
            for variant, layers in (("base", 6), ("deep", 8)):
                ckpt, gold = export_golden_v9(
                    Path(td) / variant,
                    variant=variant,
                    use_relu_sq=True,
                    d_model=64,
                    n_heads=4,
                    n_layers=layers,
                    ffn_mult=2,
                    actor_h3_blocks=0,
                    critic_h3_blocks=1,
                    seed=42,
                    states=states,
                )
                self.assertTrue(ckpt.exists())
                self.assertTrue(gold.exists())

    def test_forge_v9_cpu_smoke_single_and_dual(self) -> None:
        oracle = forge_v9.R0DuelOracleNet(in_dim=16, hidden_dim=32)
        fa = torch.randn((12, 16))
        fb = torch.randn((12, 16))
        ts0 = torch.randint(0, 2, (12,)).float()
        ts1 = torch.randint(0, 2, (12,)).float()
        losses = forge_v9.train_r0_duel_oracle(oracle, fa, fb, ts0, ts1, epochs=4, batch_size=6)
        self.assertEqual(len(losses), 4)
        self.assertTrue(all(x >= 0.0 for x in losses))

        decks = forge_v9.load_decks(META_TOML)[:3]
        opps = [str(d["share_code"]) for d in decks]
        net_a = RetaimNetV9(RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2)).eval()
        net_b = RetaimNetV9(RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2)).eval()
        ev_single = forge_v9.BlindDeckEvaluator(net_a, torch.device("cpu"), num_workers=2)
        rep1 = forge_v9.run_forge_v9(
            ev_single,
            decks,
            opps,
            num_candidates=3,
            stage1_pairs=1,
            stage1_sims=2,
            stage2_top=2,
            stage2_pairs=1,
            stage2_sims=2,
            num_worlds=1,
            max_lethal_depth=3,
            seed=123,
        )
        self.assertEqual(len(rep1["stage2_results"]), 2)
        self.assertFalse(rep1["anti_cheese_active"])

        ev_dual = forge_v9.BlindDeckEvaluator(net_a, torch.device("cpu"), anti_cheese_net=net_b, num_workers=2)
        rep2 = forge_v9.run_forge_v9(
            ev_dual,
            decks,
            opps,
            num_candidates=2,
            stage1_pairs=1,
            stage1_sims=2,
            stage2_top=1,
            stage2_pairs=1,
            stage2_sims=2,
            num_worlds=1,
            max_lethal_depth=3,
            seed=456,
        )
        self.assertEqual(len(rep2["stage2_results"]), 1)
        self.assertTrue(rep2["anti_cheese_active"])
        md = forge_v9.render_forge_v9_dossier(rep2, forge_v9.load_chs_names())
        self.assertIn("Forge v9", md)

    def test_v9_init_from_serving_and_resume_with_explicit_wd(self) -> None:
        raw_e = torch.randn((16, 32)) * 2.5
        capped = radial_soft_cap(raw_e, 1.5)
        restored = invert_radial_soft_cap(capped, 1.5)
        self.assertTrue(torch.allclose(raw_e, restored, rtol=1e-4, atol=1e-4))

        with tempfile.TemporaryDirectory(prefix="retaim_v9_init_") as td:
            td_p = Path(td)
            stem = str(td_p / "src")
            base_cfg = TrainConfig(
                preset="cpu",
                arch="v9",
                num_envs=8,
                rollout_steps=8,
                total_updates=1,
                minibatch_size=32,
                ppo_epochs=1,
                ppg_every=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                use_block_attnres=True,
                attnres_groups=2,
                compile_mode="none",
                precision="f32",
                optimizer="sliced-soap",
                soap_freq=20,
                weight_decay=0.01,
                id_emb_wd=0.08,
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                pfsp_pool_size=0,
                eval_every=0,
                save_every=1,
                log_every=1,
                save_path=stem,
                decks_path=str(META_TOML),
                seed=11,
            )
            run_training(base_cfg)

            # Serving-only checkpoint WITHOUT sidecar or `.train_weights.safetensors` must fail closed.
            bare_dir = td_p / "bare"
            bare_dir.mkdir()
            bare_ckpt = bare_dir / "model.safetensors"
            shutil.copy2(f"{stem}.safetensors", bare_ckpt)
            with self.assertRaises(RuntimeError):
                run_training(
                    TrainConfig(
                        **{
                            **base_cfg.__dict__,
                            "init_from_path": str(bare_ckpt),
                            "save_path": str(td_p / "out_bare"),
                        }
                    )
                )

            # Serving checkpoint + `.gts_encoder.safetensors` sidecar (no `.train_weights`) succeeds & unbakes.
            sidecar_dir = td_p / "with_sidecar"
            sidecar_dir.mkdir()
            sc_ckpt = sidecar_dir / "model.safetensors"
            shutil.copy2(f"{stem}.safetensors", sc_ckpt)
            shutil.copy2(f"{stem}.gts_encoder.safetensors", sidecar_dir / "model.gts_encoder.safetensors")
            run_training(
                TrainConfig(
                    **{
                        **base_cfg.__dict__,
                        "init_from_path": str(sc_ckpt),
                        "save_path": str(td_p / "out_sc"),
                    }
                )
            )
            self.assertTrue((td_p / "out_sc.safetensors").exists())

            # `--resume` with explicit matching `weight_decay` must NOT trip on `id_emb_wd` group.
            run_training(
                TrainConfig(
                    **{
                        **base_cfg.__dict__,
                        "resume_path": stem,
                        "target_updates": 2,
                        "explicit_weight_decay": True,
                        "weight_decay": 0.01,
                        "save_path": stem,
                    }
                )
            )
            # `--resume` with explicit mismatched `id_emb_wd` fails closed without override flag.
            with self.assertRaises(ValueError):
                run_training(
                    TrainConfig(
                        **{
                            **base_cfg.__dict__,
                            "resume_path": stem,
                            "target_updates": 3,
                            "explicit_id_emb_wd": True,
                            "id_emb_wd": 0.15,
                            "save_path": stem,
                        }
                    )
                )
            # With `--allow-resume-override`, mismatched `id_emb_wd` succeeds.
            run_training(
                TrainConfig(
                    **{
                        **base_cfg.__dict__,
                        "resume_path": stem,
                        "target_updates": 3,
                        "explicit_id_emb_wd": True,
                        "id_emb_wd": 0.15,
                        "allow_resume_override": True,
                        "save_path": stem,
                    }
                )
            )

    def test_v9_next_round_nrs_targets_and_ppg_compile_zero_breaks(self) -> None:
        # Phase nibble sits at bits 24..27; PHASE_ACTION == 3.
        cur_nrs = torch.tensor(
            [
                [0x03_000011, 0x03_000077],
                [0x03_000022, 0x03_000088],
                [0x04_000033, 0x03_000099],
                [0x02_000044, 0x03_0000AA],
                [0x03_000055, 0x03_0000BB],
                [0x03_000066, 0x03_0000CC],
            ],
            dtype=torch.uint32,
        )
        cur_round = torch.tensor(
            [
                [1, 1],
                [1, 1],
                [1, 2],
                [2, 1],
                [2, 2],
                [2, 2],
            ],
            dtype=torch.uint16,
        )
        dones = torch.tensor(
            [
                [0, 0],
                [0, 1],
                [0, 0],
                [0, 0],
                [0, 0],
                [0, 0],
            ],
            dtype=torch.uint8,
        )
        tgt = _compute_next_round_nrs_targets(cur_nrs, cur_round, dones)
        self.assertEqual(tgt.dtype, torch.int32)
        # Env 0: round 1 steps predict earliest round-2 Action-Start (0x03_000055); round 2 -> 0.
        self.assertEqual(
            tgt[:, 0].tolist(),
            [0x03_000055, 0x03_000055, 0x03_000055, 0, 0, 0],
        )
        # Env 1: done boundary at t=1 isolates episodes; round 1 new ep at t=3 predicts 0x03_0000BB.
        self.assertEqual(tgt[:, 1].tolist(), [0, 0, 0, 0x03_0000BB, 0, 0])

        cfg = RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2)
        net = RetaimNetV9(cfg).train()
        bsz = 4
        obs = torch.randn((bsz, ACTOR_OBS_DIM))
        tok = torch.zeros((bsz, NUM_ENTITY_TOKENS), dtype=torch.int32)
        eq = torch.zeros((bsz, CHAR_EQUIP_SLOTS), dtype=torch.int32)
        priv = torch.zeros((bsz, PRIVILEGED_DIM))
        mask = torch.ones((bsz, ACTION_SPACE_SIZE))
        md = torch.zeros((bsz, MY_DECK_SLOTS), dtype=torch.int32)
        oh = torch.zeros((bsz, 10), dtype=torch.int32)
        seed_t = torch.tensor(12345, dtype=torch.int64)
        out1 = net.forward_all(
            obs,
            tok,
            eq,
            priv,
            mask,
            my_deck_ids=md,
            opp_hand_ids=oh,
            use_live_encoder=True,
            ppg_id_dropout=0.25,
            ppg_char_id_dropout=0.15,
            ir_slot_dropout=0.0,
            drop_seed=seed_t,
        )
        out2 = net.forward_all(
            obs,
            tok,
            eq,
            priv,
            mask,
            my_deck_ids=md,
            opp_hand_ids=oh,
            use_live_encoder=True,
            ppg_id_dropout=0.25,
            ppg_char_id_dropout=0.15,
            ir_slot_dropout=0.0,
            drop_seed=seed_t,
        )
        self.assertTrue(torch.allclose(out1.oracle_win_logit, out2.oracle_win_logit))
        self.assertTrue(torch.allclose(out1.oracle_win_iaac_logit, out2.oracle_win_iaac_logit))

        assert net.gts_encoder is not None and out1.ir_hidden is not None
        aux_bf16 = net.gts_encoder.compute_aux_loss(
            out1.ir_hidden.to(torch.bfloat16),
            net.static_sem,
            net.bus_prod,
            net.bus_cons,
        )
        self.assertTrue(bool(torch.isfinite(aux_bf16).item()))
        aux_bf16.backward()

        torch._dynamo.reset()
        explanation = torch._dynamo.explain(net.forward_all)(
            obs,
            tok,
            eq,
            priv,
            mask,
            my_deck_ids=md,
            opp_hand_ids=oh,
            use_live_encoder=True,
            ppg_id_dropout=0.25,
            ppg_char_id_dropout=0.15,
            ir_slot_dropout=0.10,
            drop_seed=seed_t,
        )
        self.assertEqual(explanation.graph_break_count, 0, f"Unexpected Dynamo graph breaks: {explanation}")

    def test_rebake_loads_real_sparse_static_sem_bin(self) -> None:
        bin_path = REPO_ROOT / "crates" / "retaim-core" / "src" / "v2" / "generated" / "static_sem.bin"
        self.assertTrue(bin_path.exists())
        got = rebake_gts_ir._load_static_sem(bin_path)
        ref = torch.tensor(native.static_sem_table(), dtype=torch.float32).view(
            rebake_gts_ir.VOCAB_SIZE, rebake_gts_ir.STATIC_SEM_DIM
        )
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        self.assertEqual((got - ref).abs().max().item(), 0.0)

    def test_forge_v9_generates_mutations_with_large_seed_pool_and_draw_credit(self) -> None:
        m_wr, s0_wr, s1_wr, mr = forge_v9._summarize_eval(
            {
                "a_wins": 1,
                "b_wins": 1,
                "draws": 2,
                "a_s0_wins": 1,
                "a_s1_wins": 0,
                "pair_scores_a": [0.75, 0.25],
                "mean_round": 4.0,
                "game_winners": [0, 255, 255, 1],
            }
        )
        self.assertAlmostEqual(m_wr, 0.5)
        self.assertAlmostEqual(s0_wr, 0.75)
        self.assertAlmostEqual(s1_wr, 0.25)
        self.assertAlmostEqual(mr, 4.0)

        decks = forge_v9.load_decks(META_TOML)[:20]
        self.assertGreaterEqual(len(decks), 20)
        opps = [str(d["share_code"]) for d in decks[:4]]
        net = RetaimNetV9(RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2)).eval()
        ev = forge_v9.BlindDeckEvaluator(net, torch.device("cpu"), num_workers=2)
        rep = forge_v9.run_forge_v9(
            ev,
            decks,
            opps,
            num_candidates=8,
            stage1_pairs=1,
            stage1_sims=1,
            stage2_top=8,
            stage2_pairs=1,
            stage2_sims=1,
            num_worlds=1,
            max_lethal_depth=2,
            seed=7,
        )
        self.assertEqual(len(rep["stage2_results"]), 8)
        self.assertTrue(any(int(c["swap_k"]) == 0 for c in rep["stage2_results"]))
        self.assertTrue(any(int(c["swap_k"]) > 0 for c in rep["stage2_results"]))

    def test_v9_lethal_capture_skips_pfsp_and_expand_topk_populates_my_deck(self) -> None:
        n_envs = 4
        k = 2
        env = native.PyBatchEnv(n_envs, 77, 0.0, str(META_TOML), 0.0, 0.0, None, 0.0, 1.0)
        env.enable_lethal_capture(16)
        buf, ptrs = alloc_step_host_buf(n_envs, is_bf16=False, pin=False)
        env.encode_all_into_ptrs(ptrs)
        acts = torch.zeros((n_envs,), dtype=torch.int32)
        for i in range(n_envs):
            legal = torch.nonzero(buf["mask"][i] > 0.5, as_tuple=False).squeeze(-1)
            acts[i] = legal[0].to(torch.int32)
        pfsp_am = torch.full((n_envs,), -1, dtype=torch.int32)
        env.step_range_into_ptrs_with_argmax(
            0, n_envs, acts.data_ptr(), False, ptrs, pfsp_am.data_ptr(), False
        )
        lm_cap = 16
        lm_obs = torch.zeros((lm_cap, ACTOR_OBS_DIM), dtype=torch.float32)
        lm_tok = torch.zeros((lm_cap, NUM_ENTITY_TOKENS), dtype=torch.int32)
        lm_eq = torch.zeros((lm_cap, CHAR_EQUIP_SLOTS), dtype=torch.int32)
        lm_mask = torch.zeros((lm_cap, ACTION_SPACE_SIZE), dtype=torch.float32)
        lm_tgt = torch.zeros((lm_cap,), dtype=torch.int32)
        lm_md = torch.zeros((lm_cap, MY_DECK_SLOTS), dtype=torch.int32)
        stats = env.mine_lethal_into_ptrs(
            lm_cap,
            lm_obs.data_ptr(),
            lm_tok.data_ptr(),
            lm_eq.data_ptr(),
            lm_mask.data_ptr(),
            lm_tgt.data_ptr(),
            lm_md.data_ptr(),
            5,
            128,
            2,
        )
        self.assertEqual(stats["candidates_seen"], 0)
        self.assertEqual(stats["written"], 0)

        env.encode_all_into_ptrs(ptrs)
        actions_k = torch.full((2, k), -1, dtype=torch.int64)
        for r in range(2):
            legal = torch.nonzero(buf["mask"][r] > 0.5, as_tuple=False).squeeze(-1)
            actions_k[r, 0] = legal[0].to(torch.int64)
        c_buf, c_ptrs = alloc_step_host_buf(2 * k, is_bf16=False, pin=False)
        c_buf["my_deck"].fill_(-999)
        env.expand_topk_into_ptrs(2, k, actions_k.data_ptr(), c_ptrs, 0)
        dones = c_buf["dones"]
        for idx in range(2 * k):
            if int(dones[idx].item()) == 0:
                self.assertTrue(bool((c_buf["my_deck"][idx] >= 0).all()))

    def test_v9_grad_accum_equivalence_and_cpu_smoke(self) -> None:
        torch.manual_seed(123)
        cfg_net = RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, n_layers=2, attnres_groups=2)
        net = RetaimNetV9(cfg_net).train()
        bsz = 8
        obs = torch.randn((bsz, ACTOR_OBS_DIM))
        tok = torch.zeros((bsz, NUM_ENTITY_TOKENS), dtype=torch.int32)
        eq = torch.zeros((bsz, CHAR_EQUIP_SLOTS), dtype=torch.int32)
        priv = torch.randn((bsz, PRIVILEGED_DIM))
        mask = torch.ones((bsz, ACTION_SPACE_SIZE))
        act = torch.randint(0, ACTION_SPACE_SIZE, (bsz,), dtype=torch.int32)
        tgt = torch.zeros((bsz, 9), dtype=torch.float32)
        tgt[:, 0] = -4.0  # old_lp
        tgt[:, 2] = torch.randn((bsz,))  # adv
        tgt[:, 4] = torch.randint(0, 2, (bsz,)).float()  # z_t
        tgt[:, 5] = 1.0  # lm
        tgt[:, 6] = 1.0  # sp
        tgt[:, 7] = 1.0  # aux_valid
        tgt[:, 8] = torch.randn((bsz,))  # aux_hp
        hl = torch.softmax(torch.randn((bsz, HL_NUM_BINS)), dim=-1)
        ko = torch.randint(0, 2, (bsz, 2)).float()
        surv = torch.randint(0, 2, (bsz, 6)).float()
        md = torch.zeros((bsz, MY_DECK_SLOTS), dtype=torch.int32)
        oh = torch.zeros((bsz, 10), dtype=torch.int32)
        belief_col_w = torch.ones((32,), dtype=torch.float32)
        hl_centers = torch.linspace(-1.0, 1.0, HL_NUM_BINS)

        with unittest.mock.patch("retaim_train.train.V9_ADT_ENT_COEF", 0.0):
            net.zero_grad(set_to_none=True)
            loss_full, _ = _compute_ppo_loss(
                net, obs, tok, eq, priv, mask, act, tgt, hl, ko, surv, None,
                belief_col_w, hl_centers, 0.2, 0.18, 0.25, 0.015, 0.0, None,
                sp_only_value_loss=True, opp_hand=oh, my_deck=md,
            )
            loss_full.backward()
            full_grads = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}
            self.assertGreater(len(full_grads), 0)

            net.zero_grad(set_to_none=True)
            for s0 in (0, 4):
                sl = slice(s0, s0 + 4)
                loss_m, _ = _compute_ppo_loss(
                    net, obs[sl], tok[sl], eq[sl], priv[sl], mask[sl], act[sl], tgt[sl],
                    hl[sl], ko[sl], surv[sl], None,
                    belief_col_w, hl_centers, 0.2, 0.18, 0.25, 0.015, 0.0, None,
                    sp_only_value_loss=True, opp_hand=oh[sl], my_deck=md[sl],
                )
                (loss_m * 0.5).backward()
        for n, p in net.named_parameters():
            if n in full_grads and p.grad is not None:
                self.assertTrue(
                    torch.allclose(p.grad, full_grads[n], rtol=1e-4, atol=1e-5),
                    f"grad mismatch on {n}: max_abs={float((p.grad - full_grads[n]).abs().max().item())}",
                )

        with tempfile.TemporaryDirectory(prefix="retaim_v9_ga_") as td:
            stem = str(Path(td) / "v9_ga")
            tcfg = TrainConfig(
                preset="cpu",
                arch="v9",
                num_envs=8,
                rollout_steps=8,
                total_updates=2,
                minibatch_size=16,
                grad_accum=2,
                ppo_epochs=1,
                ppg_every=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                use_block_attnres=True,
                attnres_groups=2,
                compile_mode="none",
                precision="f32",
                optimizer="sliced-soap",
                soap_freq=20,
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                pfsp_pool_size=0,
                eval_every=0,
                save_every=2,
                log_every=1,
                save_path=stem,
                decks_path=str(META_TOML),
                seed=23,
            )
            run_training(tcfg)
            self.assertTrue(Path(f"{stem}.safetensors").exists())
            st = json.loads(Path(f"{stem}.state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["update"], 2)

    def test_v9_stop_at_update_keeps_wsd_target_schedule(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_v9_stop_at_") as td:
            stem = str(Path(td) / "v9_stop")
            tcfg = TrainConfig(
                preset="cpu",
                arch="v9",
                use_gts_ir_net=False,
                ppg_ir_slot_dropout=0.0,
                num_envs=8,
                rollout_steps=8,
                total_updates=4,
                target_updates=4,
                stop_at_update=1,
                lr_schedule="wsd",
                minibatch_size=32,
                ppo_epochs=1,
                ppg_every=2,
                d_model=64,
                n_heads=4,
                n_layers=2,
                use_block_attnres=False,
                compile_mode="none",
                precision="f32",
                optimizer="sliced-soap",
                soap_freq=20,
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                pfsp_pool_size=0,
                eval_every=0,
                save_every=10,
                log_every=10,
                save_path=stem,
                decks_path=str(META_TOML),
                seed=31,
            )
            run_training(tcfg)
            self.assertTrue(Path(f"{stem}.safetensors").exists())
            self.assertTrue(Path(f"{stem}.state.json").exists())
            st = json.loads(Path(f"{stem}.state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["update"], 1)
            rows = [
                r
                for line in Path(f"{stem}.metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
                and (r := json.loads(line)).get("type") == "train"
            ]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["update"], 1)
            # Confirm WSD plateau LR stayed at peak (target=4, decay_start=3 -> u0 is plateau)
            self.assertAlmostEqual(rows[0]["lr"], tcfg.lr, places=9)

    def test_m4_safety_gates_resume_gen_ckpt_and_sliced_soap_lockstep(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_m4_gates_") as td:
            td_p = Path(td)
            stem = str(td_p / "m4g")
            # 1. `--resume` without `target_updates` must raise ValueError.
            with self.assertRaises(ValueError):
                run_training(
                    TrainConfig(
                        preset="cpu",
                        arch="v9",
                        num_envs=8,
                        rollout_steps=8,
                        total_updates=1,
                        minibatch_size=32,
                        resume_path=stem,
                        save_path=stem,
                    )
                )
            # 2. Eager `--champ-ckpt` validation fails fast before update 1 on corrupt safetensors.
            from safetensors import SafetensorError

            bad_champ = td_p / "bad_champ.safetensors"
            bad_champ.write_bytes(b"not a safetensors file")
            with self.assertRaises((ValueError, RuntimeError, SafetensorError)):
                run_training(
                    TrainConfig(
                        preset="cpu",
                        arch="v9",
                        num_envs=8,
                        rollout_steps=8,
                        total_updates=1,
                        minibatch_size=32,
                        champ_ckpt_path=str(bad_champ),
                        champ_eval_every=10,
                        champ_eval_games=2,
                        save_path=stem,
                    )
                )
            # 3. Atomic generation checkpoints (zero `.train.pt`, <=2 gens pruned),
            #    rewind safety (never self-deletes newly written `u000001` when higher stale dirs exist),
            #    Gate 4 persistence, and load-bearing SlicedSOAP lockstep across BOTH lethal_mine + r0_aux!
            from unittest.mock import patch

            from retaim_train import train as train_mod

            # Pre-seed stale higher-numbered gen dirs (regression test for P0 self-delete bug).
            gen_root = Path(f"{stem}_gen")
            (gen_root / "u000010").mkdir(parents=True, exist_ok=True)
            (gen_root / "u000020").mkdir(parents=True, exist_ok=True)

            cfg = TrainConfig(
                preset="cpu",
                arch="v9",
                num_envs=8,
                rollout_steps=16,
                total_updates=3,
                minibatch_size=64,
                ppo_epochs=1,
                ppg_every=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                use_gts_ir_net=False,
                use_block_attnres=False,
                compile_mode="none",
                precision="f32",
                optimizer="sliced-soap",
                soap_freq=20,
                lethal_mine_cap=8,
                lethal_mine_coef=0.04,
                r0_aux_coef=0.10,
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                pfsp_pool_size=0,
                eval_every=0,
                save_every=1,
                log_every=1,
                save_path=stem,
                decks_path=str(META_TOML),
                seed=77,
            )

            bc_calls = 0
            r0_calls = 0
            orig_fwd_policy = RetaimNetV9.forward_policy
            orig_fwd_r0 = RetaimNetV9.forward_r0_aux
            orig_r0_buf_cls = train_mod.R0EpisodeBuffer

            def _fake_mine(_env, _cap, lm_obs, lm_tok, lm_eq, lm_mask, lm_tgt, lm_md):
                lm_obs[:2].zero_()
                lm_tok[:2].zero_()
                lm_eq[:2].zero_()
                lm_mask[:2].zero_()
                lm_mask[:2, 0] = 1.0
                lm_tgt[:2] = 0
                lm_md[:2].zero_()
                return {"candidates_seen": 2, "mined_total": 2, "written": 2}

            class _SeededR0Buffer(orig_r0_buf_cls):
                def __init__(self, num_envs: int, max_cap: int = 8192) -> None:
                    super().__init__(num_envs, max_cap=max_cap)
                    z_tok = torch.zeros((6,), dtype=torch.int32)
                    z_md = torch.zeros((30,), dtype=torch.int32)
                    self._rows.append((z_tok, z_md, 0, 0, 4, 0))
                    self._rows.append((z_tok.clone(), z_md.clone(), 1, 0, 5, 1))

            def _spy_fwd_policy(self_m, obs, *args, **kwargs):
                nonlocal bc_calls
                if kwargs.get("use_live_encoder") and obs.shape[0] == 2:
                    bc_calls += 1
                return orig_fwd_policy(self_m, obs, *args, **kwargs)

            def _spy_fwd_r0(self_m, *args, **kwargs):
                nonlocal r0_calls
                r0_calls += 1
                return orig_fwd_r0(self_m, *args, **kwargs)

            # First verify rewind to u000001 never deletes itself when u000010/u000020 exist.
            rewind_cfg = TrainConfig(**{**cfg.__dict__, "total_updates": 1})
            run_training(rewind_cfg)
            latest_rw = json.loads((gen_root / "LATEST.json").read_text(encoding="utf-8"))
            self.assertEqual(latest_rw["gen_dir"], "u000001")
            self.assertTrue((gen_root / "u000001" / "ckpt.safetensors").exists())
            self.assertTrue(Path(f"{stem}.safetensors").is_symlink())
            self.assertTrue(Path(f"{stem}.safetensors").exists())
            rw_dirs = sorted(p.name for p in gen_root.iterdir() if p.is_dir())
            self.assertEqual(len(rw_dirs), 2, f"expected 2 kept gen dirs, got {rw_dirs}")
            self.assertIn("u000001", rw_dirs)

            # Fresh 3-update run triggering BOTH folded lethal_mine BC and R0 aux on every update.
            with (
                patch.object(train_mod, "_mine_lethal_into_buffers", side_effect=_fake_mine),
                patch.object(train_mod, "R0EpisodeBuffer", _SeededR0Buffer),
                patch.object(RetaimNetV9, "forward_policy", _spy_fwd_policy),
                patch.object(RetaimNetV9, "forward_r0_aux", _spy_fwd_r0),
            ):
                run_training(cfg)

            self.assertGreaterEqual(bc_calls, 3, f"folded lethal_mine BC did not fire every update: {bc_calls}")
            self.assertGreaterEqual(r0_calls, 3, f"folded r0_aux did not fire every update: {r0_calls}")
            self.assertFalse(Path(f"{stem}.train.pt").exists())
            latest = json.loads((gen_root / "LATEST.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["update"], 3)
            gen_dirs = sorted(p.name for p in gen_root.iterdir() if p.is_dir())
            self.assertLessEqual(len(gen_dirs), 2, f"expected <=2 kept gen dirs, got {gen_dirs}")
            self.assertTrue(Path(f"{stem}.safetensors").is_symlink())
            self.assertTrue(Path(f"{stem}.opt.safetensors").exists())

            # Inject synthetic Gate 4 window into latest state.json and verify resume restores it.
            st_p = gen_root / latest["gen_dir"] / "ckpt.state.json"
            st = json.loads(st_p.read_text(encoding="utf-8"))
            st["health_gate"] = {
                "markout_consec_fails": 1,
                "pg_losses_window": [-0.01, -0.02],
                "pg_window_checked": True,
            }
            st_p.write_text(json.dumps(st), encoding="utf-8")

            # Verify all SlicedSOAP step tensors in saved opt.safetensors agree (zero 3-way desync!).
            from safetensors import safe_open

            with safe_open(f"{stem}.opt.safetensors", framework="pt", device="cpu") as sf:
                soap_steps = {
                    k: int(sf.get_tensor(k).item())
                    for k in sf.keys()  # noqa: SIM118
                    if k.startswith("opt0.") and k.endswith(".step")
                }
            self.assertTrue(len(soap_steps) > 0, f"expected opt0 step keys in {stem}.opt.safetensors")
            uniq_steps = set(soap_steps.values())
            self.assertEqual(
                len(uniq_steps),
                1,
                f"SlicedSOAP step desync detected! unique={uniq_steps}, sample={list(soap_steps.items())[:10]}",
            )

            # Resume to target_updates=4 and verify Gate 4 persistence survived.
            run_training(
                TrainConfig(
                    **{
                        **cfg.__dict__,
                        "resume_path": stem,
                        "target_updates": 4,
                        "save_every": 1,
                    }
                )
            )
            st_after = json.loads(Path(f"{stem}.state.json").read_text(encoding="utf-8"))
            self.assertEqual(st_after["update"], 4)
            self.assertTrue(st_after["health_gate"]["pg_window_checked"])
            self.assertEqual(st_after["health_gate"]["pg_losses_window"], [-0.01, -0.02])

    def test_init_from_v9_syncs_missing_critic_win_iaac_only(self) -> None:
        from safetensors import safe_open

        from retaim_train.model_v9 import export_safetensors_v9

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_m = RetaimNetV9Config(
                d_model=64,
                n_heads=4,
                n_layers=2,
                use_gts_ir_net=False,
                use_block_attnres=False,
                use_critic_opp_hand=True,
            )
            src = RetaimNetV9(cfg_m)
            with torch.no_grad():
                src.critic_win.weight.fill_(1.25)
                src.critic_win.bias.fill_(-0.5)
                src.critic_win_iaac.weight.fill_(-3.5)
                src.critic_win_iaac.bias.fill_(2.0)

            # Distinct stems so serving.safetensors has NO sibling .train_weights.safetensors.
            serving_path = root / "serving_only.safetensors"
            full_path = root / "full_ckpt.train_weights.safetensors"
            export_safetensors_v9(src, serving_path, cfg_m, bake_serving=True)
            export_safetensors_v9(src, full_path, cfg_m, bake_serving=False)

            base_kwargs = {
                "preset": "cpu",
                "arch": "v9",
                "num_envs": 8,
                "rollout_steps": 8,
                "total_updates": 1,
                "minibatch_size": 64,
                "ppo_epochs": 1,
                "ppg_every": 1,
                "d_model": 64,
                "n_heads": 4,
                "n_layers": 2,
                "use_gts_ir_net": False,
                "use_block_attnres": False,
                "compile_mode": "none",
                "precision": "f32",
                "optimizer": "adamw",
                "lr": 0.0,
                "lr_schedule": "cosine",
                "warmup_updates": 0,
                "use_critic_opp_hand": True,
                "deferred_mc_value": True,
                "pfsp_pool_size": 0,
                "eval_every": 0,
                "save_every": 1,
                "log_every": 1,
                "decks_path": str(META_TOML),
                "seed": 19,
            }

            out_serving = root / "out_serving"
            run_training(
                TrainConfig(**base_kwargs, init_from_path=str(serving_path), save_path=str(out_serving))
            )
            with safe_open(f"{out_serving}.train_weights.safetensors", framework="pt", device="cpu") as sf:
                cw_w = sf.get_tensor("critic_win.weight")
                cw_b = sf.get_tensor("critic_win.bias")
                iaac_w = sf.get_tensor("critic_win_iaac.weight")
                iaac_b = sf.get_tensor("critic_win_iaac.bias")
            torch.testing.assert_close(iaac_w, cw_w, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(iaac_b, cw_b, atol=1e-6, rtol=1e-6)

            out_full = root / "out_full"
            run_training(
                TrainConfig(**base_kwargs, init_from_path=str(full_path), save_path=str(out_full))
            )
            with safe_open(f"{out_full}.train_weights.safetensors", framework="pt", device="cpu") as sf:
                iaac_w_full = sf.get_tensor("critic_win_iaac.weight")
                iaac_b_full = sf.get_tensor("critic_win_iaac.bias")
            torch.testing.assert_close(iaac_w_full, torch.full_like(iaac_w_full, -3.5), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(iaac_b_full, torch.full_like(iaac_b_full, 2.0), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
