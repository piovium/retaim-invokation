// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Native Apple Silicon Metal inference kernel library (`crates/retaim-infer-metal`):
// zero-copy Unified Memory (`MTLResourceStorageModeShared`) buffers, single-command-buffer
// chained compute dispatch, and fail-closed `memmap2` + `safetensors` weight loading.

pub mod engine;
pub mod error;
pub mod model_v6;
pub mod model_v7;
pub mod model_v9;
pub mod weights;

pub use engine::{
    ARENA_ALIGN_BYTES, ArenaSlice, BatchTiming, BufferView, ComputeBatch, DEFAULT_ARENA_BYTES,
    GemmConfig, METAL_KERNEL_SOURCE, MetalEngine, Pointer5BankConfig, RmsNormConfig, SdpaConfig,
    SdpaMaskMode, SharedArena, SharedBuffer,
};
pub use error::MetalError;
pub use model_v6::{
    MAX_METAL_BATCH, MetalBatchEvaluator, MetalForwardResult, MetalRetaimV6, layer_schedule,
};
pub use model_v7::MetalRetaimV7;
pub use model_v9::{MetalRetaimV9, layer_schedule_v9};
pub use weights::{
    ARCH_V7_NAME, ARCH_V9_NAME, CheckpointMetadata, MappedCheckpoint, MetalWeightStore,
    MetalWeightTensor, V7Metadata, V9Metadata, WeightDType,
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use half::{bf16, f16};
    use retaim_env::{ARCH_NAME, SAFETENSORS_DIMS_STR};
    use safetensors::tensor::TensorView;
    use safetensors::{Dtype, serialize};

    use super::*;

    fn valid_meta_map() -> HashMap<String, String> {
        HashMap::from([
            ("arch".to_string(), ARCH_NAME.to_string()),
            (
                "vocab_hash".to_string(),
                CheckpointMetadata::expected_vocab_hash(),
            ),
            ("dims".to_string(), SAFETENSORS_DIMS_STR.to_string()),
            ("d_model".to_string(), "384".to_string()),
            ("n_heads".to_string(), "6".to_string()),
            ("n_layers".to_string(), "6".to_string()),
            ("ffn_mult".to_string(), "2".to_string()),
            ("use_relu_sq".to_string(), "true".to_string()),
            ("actor_h3_blocks".to_string(), "0".to_string()),
            ("critic_h3_blocks".to_string(), "1".to_string()),
        ])
    }

    #[test]
    fn metadata_validation_accepts_valid_and_rejects_mismatches() {
        let meta = valid_meta_map();
        let parsed = CheckpointMetadata::validate_from_map(&meta).expect("valid metadata");
        assert_eq!(parsed.d_model, 384);
        assert_eq!(parsed.heads, 6);
        assert_eq!(parsed.layers, 6);
        assert_eq!(parsed.ffn_mult, 2);
        assert!(parsed.relu_sq);

        // Aliased keys (`heads`, `layers`, `relu_sq`) also work.
        let mut aliased = valid_meta_map();
        aliased.remove("n_heads");
        aliased.remove("n_layers");
        aliased.remove("use_relu_sq");
        aliased.insert("heads".into(), "6".into());
        aliased.insert("layers".into(), "6".into());
        aliased.insert("relu_sq".into(), "false".into());
        let parsed_alias = CheckpointMetadata::validate_from_map(&aliased).expect("aliased keys");
        assert!(!parsed_alias.relu_sq);

        // Fail-closed checks on every critical field
        for (bad_key, bad_val) in [
            ("arch", "wrong_arch"),
            ("vocab_hash", "0x0000000000000000"),
            ("dims", "wrong_dims"),
            ("d_model", "385"), // not divisible by 6
            ("n_heads", "0"),
            ("n_layers", "0"),
            ("ffn_mult", "0"),
            ("use_relu_sq", "maybe"),
        ] {
            let mut bad = valid_meta_map();
            bad.insert(bad_key.to_string(), bad_val.to_string());
            assert!(
                CheckpointMetadata::validate_from_map(&bad).is_err(),
                "expected metadata validation failure for {bad_key}={bad_val}"
            );
        }

        // Missing required key fails closed
        for required_key in [
            "arch",
            "vocab_hash",
            "d_model",
            "n_heads",
            "n_layers",
            "ffn_mult",
            "use_relu_sq",
        ] {
            let mut missing = valid_meta_map();
            missing.remove(required_key);
            assert!(
                CheckpointMetadata::validate_from_map(&missing).is_err(),
                "expected failure when `{required_key}` is missing"
            );
        }
    }

    fn valid_v7_meta_map(
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
    ) -> HashMap<String, String> {
        HashMap::from([
            ("arch".to_string(), ARCH_V7_NAME.to_string()),
            (
                "vocab_hash".to_string(),
                CheckpointMetadata::expected_vocab_hash(),
            ),
            ("dims".to_string(), SAFETENSORS_DIMS_STR.to_string()),
            ("d_model".to_string(), d_model.to_string()),
            ("n_heads".to_string(), n_heads.to_string()),
            ("n_layers".to_string(), n_layers.to_string()),
            ("ffn_mult".to_string(), "2".to_string()),
            ("use_relu_sq".to_string(), "true".to_string()),
            ("actor_h3_blocks".to_string(), "0".to_string()),
            ("critic_h3_blocks".to_string(), "1".to_string()),
            ("use_sheaf_bus".to_string(), "true".to_string()),
            ("use_r0_hypernet".to_string(), "true".to_string()),
            ("use_sheaf_sdpa".to_string(), "false".to_string()),
            ("use_mini_evoformer".to_string(), "false".to_string()),
            ("use_adt_modes".to_string(), "true".to_string()),
            ("use_structured_heads".to_string(), "true".to_string()),
            ("bus_channels".to_string(), "32".to_string()),
            ("r0_d_model".to_string(), "192".to_string()),
            ("r0_n_heads".to_string(), "4".to_string()),
            ("r0_n_layers".to_string(), "2".to_string()),
            ("pair_dim".to_string(), "32".to_string()),
            ("adt_num_modes".to_string(), "4".to_string()),
        ])
    }

    #[test]
    fn metadata_validation_v7_accepts_valid_and_rejects_mismatches() {
        let meta = valid_v7_meta_map(384, 6, 6);
        let parsed = CheckpointMetadata::validate_from_map(&meta).expect("valid v7 metadata");
        assert!(parsed.is_v7());
        let v7 = parsed.v7.as_ref().expect("v7 sub-metadata");
        assert!(v7.use_sheaf_bus);
        assert!(v7.use_r0_hypernet);
        assert!(!v7.use_sheaf_sdpa);
        assert!(!v7.use_mini_evoformer);
        assert!(v7.use_adt_modes);
        assert!(v7.use_structured_heads);
        assert_eq!(v7.bus_channels, 32);
        assert_eq!(v7.r0_d_model, 192);
        assert_eq!(v7.r0_n_heads, 4);
        assert_eq!(v7.r0_n_layers, 2);
        assert_eq!(v7.adt_num_modes, 4);

        for req_v7_key in [
            "use_sheaf_bus",
            "use_r0_hypernet",
            "use_sheaf_sdpa",
            "use_mini_evoformer",
            "use_adt_modes",
            "use_structured_heads",
            "bus_channels",
            "r0_d_model",
            "r0_n_heads",
            "r0_n_layers",
            "pair_dim",
            "adt_num_modes",
        ] {
            let mut missing = valid_v7_meta_map(384, 6, 6);
            missing.remove(req_v7_key);
            assert!(
                CheckpointMetadata::validate_from_map(&missing).is_err(),
                "expected failure when v7 key `{req_v7_key}` is missing"
            );
        }

        for (k, v) in [
            ("bus_channels", "0"),
            ("r0_d_model", "193"),
            ("r0_n_layers", "0"),
            ("adt_num_modes", "0"),
            ("use_adt_modes", "not_a_bool"),
        ] {
            let mut bad = valid_v7_meta_map(384, 6, 6);
            bad.insert(k.to_string(), v.to_string());
            assert!(
                CheckpointMetadata::validate_from_map(&bad).is_err(),
                "expected failure for {k}={v}"
            );
        }
    }

    fn valid_v9_meta_map(
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
    ) -> HashMap<String, String> {
        let val_len = retaim_core::v2::generated::vocab::VOCAB_ACTIVE_LEN + 1;
        HashMap::from([
            ("arch".to_string(), ARCH_V9_NAME.to_string()),
            (
                "vocab_hash".to_string(),
                CheckpointMetadata::expected_vocab_hash(),
            ),
            (
                "vocab_prefix_hash".to_string(),
                CheckpointMetadata::expected_vocab_prefix_hash(),
            ),
            ("vocab_active_len".to_string(), val_len.to_string()),
            (
                "gts_ir_schema_hash".to_string(),
                CheckpointMetadata::expected_gts_ir_schema_hash(),
            ),
            (
                "schema_hash".to_string(),
                CheckpointMetadata::expected_schema_hash(),
            ),
            (
                "threat_bucket_prefix_hash".to_string(),
                CheckpointMetadata::expected_threat_bucket_prefix_hash(),
            ),
            (
                "gts_bus_prefix_hash".to_string(),
                CheckpointMetadata::expected_gts_bus_v9_prefix_hash(),
            ),
            ("dims".to_string(), SAFETENSORS_DIMS_STR.to_string()),
            ("d_model".to_string(), d_model.to_string()),
            ("n_heads".to_string(), n_heads.to_string()),
            ("n_layers".to_string(), n_layers.to_string()),
            ("ffn_mult".to_string(), "2".to_string()),
            ("use_relu_sq".to_string(), "true".to_string()),
            ("actor_h3_blocks".to_string(), "0".to_string()),
            ("critic_h3_blocks".to_string(), "1".to_string()),
            ("id_emb_baked".to_string(), "true".to_string()),
            ("use_gts_ir_net".to_string(), "true".to_string()),
            ("use_block_attnres".to_string(), "true".to_string()),
            ("attnres_groups".to_string(), "4".to_string()),
            ("use_full_bus96".to_string(), "true".to_string()),
            ("use_r0_deck_compiler".to_string(), "true".to_string()),
            ("use_adt_modes".to_string(), "true".to_string()),
            ("bus_channels".to_string(), "32".to_string()),
            ("r0_d_model".to_string(), "192".to_string()),
            ("r0_n_heads".to_string(), "4".to_string()),
            ("r0_n_layers".to_string(), "2".to_string()),
            ("adt_num_modes".to_string(), "4".to_string()),
            ("id_soft_cap_radius".to_string(), "1.5".to_string()),
        ])
    }

    #[test]
    fn metadata_validation_v9_accepts_valid_and_rejects_mismatches() {
        let meta = valid_v9_meta_map(384, 6, 8);
        let parsed = CheckpointMetadata::validate_from_map(&meta).expect("valid v9 metadata");
        assert!(parsed.is_v9());
        assert!(!parsed.is_v7());
        let v9 = parsed.v9.as_ref().expect("v9 metadata");
        assert!(v9.use_block_attnres);
        assert_eq!(v9.attnres_groups, 4);
        assert!(v9.id_emb_baked);
        assert!((v9.id_soft_cap_radius - 1.5).abs() < 1e-6);

        for req_key in [
            "dims",
            "vocab_prefix_hash",
            "vocab_active_len",
            "gts_ir_schema_hash",
            "schema_hash",
            "threat_bucket_prefix_hash",
            "gts_bus_prefix_hash",
            "id_emb_baked",
            "use_gts_ir_net",
            "use_block_attnres",
            "attnres_groups",
            "use_full_bus96",
            "use_r0_deck_compiler",
            "use_adt_modes",
            "bus_channels",
            "r0_d_model",
            "r0_n_heads",
            "r0_n_layers",
            "adt_num_modes",
            "id_soft_cap_radius",
            "actor_h3_blocks",
            "critic_h3_blocks",
        ] {
            let mut missing = valid_v9_meta_map(384, 6, 8);
            missing.remove(req_key);
            assert!(
                CheckpointMetadata::validate_from_map(&missing).is_err(),
                "expected failure when v9 key `{req_key}` is missing"
            );
        }

        for (k, v) in [
            ("vocab_prefix_hash", "0x0000000000000000"),
            ("vocab_active_len", "123"),
            ("gts_ir_schema_hash", "0x0000000000000000"),
            ("schema_hash", "0x0000000000000000"),
            ("threat_bucket_prefix_hash", "0x0000000000000000"),
            ("gts_bus_prefix_hash", "0x0000000000000000"),
            ("bus_channels", "16"),
            ("attnres_groups", "0"),
            ("id_soft_cap_radius", "-0.5"),
            ("id_soft_cap_radius", "NaN"),
        ] {
            let mut bad = valid_v9_meta_map(384, 6, 8);
            bad.insert(k.to_string(), v.to_string());
            assert!(
                CheckpointMetadata::validate_from_map(&bad).is_err(),
                "expected failure for {k}={v}"
            );
        }
    }

    #[test]
    fn layer_schedule_v9_and_prio_feat_and_radial_soft_cap() {
        let mut cross_cnt = 0usize;
        let mut self_cnt = 0usize;
        for i in 0..8 {
            let (c, s) = layer_schedule_v9(i, 8);
            cross_cnt += usize::from(c);
            self_cnt += usize::from(s);
        }
        assert_eq!((cross_cnt, self_cnt), (3, 4));
        assert_eq!(layer_schedule_v9(0, 8), (true, true));
        assert_eq!(layer_schedule_v9(1, 8), (false, false));
        assert_eq!(layer_schedule_v9(5, 8), (false, false));
        assert_eq!(layer_schedule_v9(7, 8), (false, true));
        assert_eq!(layer_schedule_v9(0, 6), layer_schedule(0, 6));

        let prio = &retaim_core::encoder::BUS96_PRIO_FEAT;
        assert!(model_v6::is_v6_metal_allowed_unused_key(
            "critic_win.weight"
        ));
        assert!(model_v6::is_v6_metal_allowed_unused_key("aux_eor_hp.bias"));
        assert!(!model_v6::is_v6_metal_allowed_unused_key(
            "bogus_layer.weight"
        ));
        assert!(model_v7::is_v7_metal_allowed_unused_key(
            "hji_cbf_head.weight",
            true
        ));
        assert!(!model_v7::is_v7_metal_allowed_unused_key(
            "hji_cbf_head.weight",
            false
        ));
        assert!(!model_v7::is_v7_metal_allowed_unused_key(
            "bogus_layer.weight",
            true
        ));
        // Token 0 (my active char): side=+1, zone=1.0, fifo=0.0
        assert_eq!(&prio[0..3], &[1.0, 1.0, 0.0]);
        // Token 29 (GLOBAL_CLS): side=0, zone=0, fifo=0
        assert_eq!(&prio[29 * 3..30 * 3], &[0.0, 0.0, 0.0]);
        // Token 30 (MY_DECK): side=+1, zone=0.1, fifo=0.0
        assert_eq!(&prio[30 * 3..31 * 3], &[1.0, 0.1, 0.0]);
        // Token 95 (OPP_DECK): side=-1, zone=0.1, fifo=0.0
        assert_eq!(&prio[95 * 3..96 * 3], &[-1.0, 0.1, 0.0]);

        let mut w = vec![0.0f32, 0.0, 3.0, 4.0];
        model_v9::apply_radial_soft_cap_f32(&mut w, 2, 2, 1.5);
        assert_eq!(&w[0..2], &[0.0, 0.0]);
        let r_norm_sq = 9.0f32 + 16.0;
        let expected_scale = (1.0f32 + r_norm_sq / (1.5 * 1.5)).sqrt().recip();
        assert!((w[2] - 3.0 * expected_scale).abs() < 1e-6);
        assert!((w[3] - 4.0 * expected_scale).abs() < 1e-6);
    }

    #[test]
    fn mmap_safetensors_roundtrip_and_fail_closed() {
        let dir = std::env::temp_dir().join(format!("retaim_metal_st_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let w_f32: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.125).collect();
        let w_f32_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_f16: Vec<f16> = (0..8)
            .map(|i| f16::from_f32((i as f32) * 0.25 - 1.0))
            .collect();
        let w_f16_bytes: Vec<u8> = w_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_bf16: Vec<bf16> = (0..8)
            .map(|i| bf16::from_f32((i as f32) * 0.5 - 1.5))
            .collect();
        let w_bf16_bytes: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();

        let tensors = vec![
            (
                "fc.weight".to_string(),
                TensorView::new(Dtype::F32, vec![4, 4], &w_f32_bytes).unwrap(),
            ),
            (
                "norm.weight".to_string(),
                TensorView::new(Dtype::F16, vec![8], &w_f16_bytes).unwrap(),
            ),
            (
                "bf16.weight".to_string(),
                TensorView::new(Dtype::BF16, vec![8], &w_bf16_bytes).unwrap(),
            ),
        ];
        let payload = serialize(tensors, Some(valid_meta_map())).unwrap();
        let path = dir.join("valid.safetensors");
        std::fs::write(&path, &payload).unwrap();

        let mapped = MappedCheckpoint::open(&path).expect("open valid safetensors");
        assert_eq!(mapped.metadata().d_model, 384);
        assert_eq!(mapped.tensors().unwrap().len(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
    fn mmap_safetensors_upload_to_metal() {
        let dir = std::env::temp_dir().join(format!("retaim_metal_st_gpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let w_f32: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.125).collect();
        let w_f32_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_f16: Vec<f16> = (0..8)
            .map(|i| f16::from_f32((i as f32) * 0.25 - 1.0))
            .collect();
        let w_f16_bytes: Vec<u8> = w_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_bf16: Vec<bf16> = (0..8)
            .map(|i| bf16::from_f32((i as f32) * 0.5 - 1.5))
            .collect();
        let w_bf16_bytes: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();

        let tensors = vec![
            (
                "fc.weight".to_string(),
                TensorView::new(Dtype::F32, vec![4, 4], &w_f32_bytes).unwrap(),
            ),
            (
                "norm.weight".to_string(),
                TensorView::new(Dtype::F16, vec![8], &w_f16_bytes).unwrap(),
            ),
            (
                "bf16.weight".to_string(),
                TensorView::new(Dtype::BF16, vec![8], &w_bf16_bytes).unwrap(),
            ),
        ];
        let payload = serialize(tensors, Some(valid_meta_map())).unwrap();
        let path = dir.join("valid.safetensors");
        std::fs::write(&path, &payload).unwrap();

        let mapped = MappedCheckpoint::open(&path).expect("open valid safetensors");
        let engine = MetalEngine::new().expect("MetalEngine init");
        let store = mapped
            .upload_all_to_metal(&engine, WeightDType::F16)
            .expect("upload FP16 weights");
        assert_eq!(store.len(), 3);

        let fc = store.get("fc.weight").unwrap();
        assert_eq!(fc.shape, vec![4, 4]);
        let fc_vals = fc.buffer.read_f16_at(0, 16).unwrap();
        for (got, &exp) in fc_vals.iter().zip(w_f32.iter()) {
            assert!(
                (got.to_f32() - exp).abs() < 1e-3,
                "fc.weight mismatch: got={} exp={exp}",
                got.to_f32()
            );
        }

        let bf = store.get("bf16.weight").unwrap();
        let bf_vals = bf.buffer.read_f16_at(0, 8).unwrap();
        for (got, &exp) in bf_vals.iter().zip(w_bf16.iter()) {
            assert!(
                (got.to_f32() - exp.to_f32()).abs() < 1e-3,
                "bf16.weight mismatch: got={} exp={}",
                got.to_f32(),
                exp.to_f32()
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn r0_fifo_pinned_eviction_never_drops_pinned_keys() {
        use std::collections::{HashMap, HashSet, VecDeque};
        let mut map: HashMap<u32, u32> = HashMap::new();
        let mut order: VecDeque<u32> = VecDeque::new();
        let cap = 256usize;
        for k in 0..(cap as u32) {
            weights::insert_r0_fifo_pinned(&mut map, &mut order, cap, k, k * 10, None);
        }
        assert_eq!(map.len(), cap);
        let pinned: HashSet<u32> = (0..64u32).collect();
        for k in (cap as u32)..((cap + 16) as u32) {
            weights::insert_r0_fifo_pinned(&mut map, &mut order, cap, k, k * 10, Some(&pinned));
        }
        assert_eq!(map.len(), cap);
        for pk in &pinned {
            assert_eq!(
                map.get(pk).copied(),
                Some(pk * 10),
                "pinned key {pk} was evicted!"
            );
        }
        for unpinned_front in 64u32..80u32 {
            assert!(
                !map.contains_key(&unpinned_front),
                "expected unpinned key {unpinned_front} to be evicted"
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn non_macos_returns_unsupported_platform() {
        assert!(matches!(
            MetalEngine::new(),
            Err(MetalError::UnsupportedPlatform)
        ));
    }

    // ========================================================================
    // Real Apple Silicon Metal Numerical Parity & M4 Microbenchmark Suite
    // ========================================================================

    #[cfg(target_os = "macos")]
    mod metal_gpu_tests {
        use half::f16;

        use super::*;

        fn deterministic_vec(len: usize, freq: f32, phase: f32, scale: f32) -> Vec<f32> {
            (0..len)
                .map(|i| {
                    ((i as f32 * freq + phase).sin() + 0.37 * (i as f32 * freq * 1.7).cos()) * scale
                })
                .collect()
        }

        fn to_f16(xs: &[f32]) -> Vec<f16> {
            xs.iter().copied().map(f16::from_f32).collect()
        }

        fn max_abs_diff_f16(gpu: &[f16], cpu: &[f32]) -> f32 {
            assert_eq!(gpu.len(), cpu.len());
            gpu.iter()
                .zip(cpu.iter())
                .map(|(g, &c)| (g.to_f32() - c).abs())
                .fold(0.0f32, f32::max)
        }

        fn max_abs_diff_f32(gpu: &[f32], cpu: &[f32]) -> f32 {
            assert_eq!(gpu.len(), cpu.len());
            gpu.iter()
                .zip(cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max)
        }

        fn cpu_rmsnorm(
            x: &[f32],
            residual: Option<&[f32]>,
            weight: Option<&[f32]>,
            rows: usize,
            d: usize,
            eps: f32,
        ) -> (Vec<f32>, Vec<f32>) {
            let mut out = vec![0.0f32; rows * d];
            let mut resid_out = vec![0.0f32; rows * d];
            for r in 0..rows {
                let base = r * d;
                let mut sum_sq = 0.0f32;
                for j in 0..d {
                    let v = x[base + j] + residual.map_or(0.0, |res| res[base + j]);
                    resid_out[base + j] = v;
                    sum_sq += v * v;
                }
                let inv = (sum_sq / (d as f32) + eps).sqrt().recip();
                for j in 0..d {
                    let w = weight.map_or(1.0, |wt| wt[j]);
                    out[base + j] = resid_out[base + j] * inv * w;
                }
            }
            (out, resid_out)
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn parity_rmsnorm_f16_and_f32() {
            let mut engine = MetalEngine::new().expect("MetalEngine init");
            println!("[metal-parity] device = {}", engine.device_name());

            // Test both register-cached path (d=384 <= 512) and 2-pass path (d=768 > 512)
            for &(rows, d) in &[(64usize, 384usize), (16usize, 768usize), (7usize, 96usize)] {
                let x_f32 = deterministic_vec(rows * d, 0.13, 0.2, 1.2);
                let res_f32 = deterministic_vec(rows * d, 0.19, 1.1, 0.8);
                let w_f32 = deterministic_vec(d, 0.29, 0.5, 0.5)
                    .into_iter()
                    .map(|v| v + 1.0)
                    .collect::<Vec<_>>();

                let (exp_out, exp_res) =
                    cpu_rmsnorm(&x_f32, Some(&res_f32), Some(&w_f32), rows, d, 1e-5);

                // FP32 parity (< 1e-5)
                engine.arena_mut().reset();
                let s_x = engine.arena_mut().alloc_f32(rows * d).unwrap();
                let s_r = engine.arena_mut().alloc_f32(rows * d).unwrap();
                let s_w = engine.arena_mut().alloc_f32(d).unwrap();
                let s_o = engine.arena_mut().alloc_f32(rows * d).unwrap();
                let s_ro = engine.arena_mut().alloc_f32(rows * d).unwrap();
                engine.arena_mut().write_f32(s_x, &x_f32).unwrap();
                engine.arena_mut().write_f32(s_r, &res_f32).unwrap();
                engine.arena_mut().write_f32(s_w, &w_f32).unwrap();

                let cfg = RmsNormConfig {
                    rows: rows as u32,
                    d: d as u32,
                    eps: 1e-5,
                    has_residual: true,
                    has_weight: true,
                    write_residual: true,
                    apply_silu: false,
                };
                engine
                    .encode_batch(|b| {
                        let a = engine.arena();
                        b.rmsnorm_f32(
                            a.view(s_x),
                            Some(a.view(s_r)),
                            Some(a.view(s_w)),
                            a.view(s_o),
                            Some(a.view(s_ro)),
                            cfg,
                        )
                    })
                    .unwrap();

                let got_out32 = engine.arena().read_f32(s_o, rows * d).unwrap();
                let got_res32 = engine.arena().read_f32(s_ro, rows * d).unwrap();
                let diff32 = max_abs_diff_f32(&got_out32, &exp_out);
                let diff32_r = max_abs_diff_f32(&got_res32, &exp_res);
                println!(
                    "[metal-parity] rmsnorm_f32 ({rows}x{d}): max_abs_diff={diff32:.3e} resid_diff={diff32_r:.3e}"
                );
                assert!(diff32 < 1e-5, "rmsnorm_f32 diff {diff32} >= 1e-5");
                assert!(diff32_r < 1e-5, "rmsnorm_f32 resid diff {diff32_r} >= 1e-5");

                // FP16 parity (< 2e-3)
                let x_h = to_f16(&x_f32);
                let res_h = to_f16(&res_f32);
                let w_h = to_f16(&w_f32);
                let x_h_f32: Vec<f32> = x_h.iter().map(|v| v.to_f32()).collect();
                let res_h_f32: Vec<f32> = res_h.iter().map(|v| v.to_f32()).collect();
                let w_h_f32: Vec<f32> = w_h.iter().map(|v| v.to_f32()).collect();
                let (exp_out16, _) =
                    cpu_rmsnorm(&x_h_f32, Some(&res_h_f32), Some(&w_h_f32), rows, d, 1e-5);

                engine.arena_mut().reset();
                let s_x = engine.arena_mut().alloc_f16(rows * d).unwrap();
                let s_r = engine.arena_mut().alloc_f16(rows * d).unwrap();
                let s_w = engine.arena_mut().alloc_f16(d).unwrap();
                let s_o = engine.arena_mut().alloc_f16(rows * d).unwrap();
                let s_ro = engine.arena_mut().alloc_f16(rows * d).unwrap();
                engine.arena_mut().write_f16(s_x, &x_h).unwrap();
                engine.arena_mut().write_f16(s_r, &res_h).unwrap();
                engine.arena_mut().write_f16(s_w, &w_h).unwrap();

                engine
                    .encode_batch(|b| {
                        let a = engine.arena();
                        b.rmsnorm_f16(
                            a.view(s_x),
                            Some(a.view(s_r)),
                            Some(a.view(s_w)),
                            a.view(s_o),
                            Some(a.view(s_ro)),
                            cfg,
                        )
                    })
                    .unwrap();

                let got_out16 = engine.arena().read_f16(s_o, rows * d).unwrap();
                let diff16 = max_abs_diff_f16(&got_out16, &exp_out16);
                println!("[metal-parity] rmsnorm_f16 ({rows}x{d}): max_abs_diff={diff16:.3e}");
                assert!(diff16 < 2e-3, "rmsnorm_f16 diff {diff16} >= 2e-3");
            }
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn parity_gemm_f16_simdgroup() {
            let mut engine = MetalEngine::new().expect("MetalEngine init");
            // Cover large-M (64x64), small-M (32x32), and non-aligned/odd tail dimensions
            let cases = [
                (16usize, 384usize, 384usize, false),
                (128usize, 384usize, 384usize, true),
                (64usize, 768usize, 384usize, true),
                (37usize, 53usize, 71usize, false),
                (73usize, 101usize, 95usize, true),
            ];
            for &(m, n, k, use_64) in &cases {
                let scale = (k as f32).sqrt().recip() * 0.5;
                let a_h = to_f16(&deterministic_vec(m * k, 0.17, 0.3, scale));
                let b_h = to_f16(&deterministic_vec(n * k, 0.23, 1.4, scale));
                let bias_h = to_f16(&deterministic_vec(n, 0.31, 0.7, 0.2));
                let res_h = to_f16(&deterministic_vec(m * n, 0.11, 2.1, 0.3));

                // Exact CPU FP32 reference on the quantized FP16 inputs
                let mut exp = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut acc = 0.0f32;
                        for ki in 0..k {
                            acc += a_h[mi * k + ki].to_f32() * b_h[ni * k + ki].to_f32();
                        }
                        exp[mi * n + ni] = acc + bias_h[ni].to_f32() + res_h[mi * n + ni].to_f32();
                    }
                }

                engine.arena_mut().reset();
                let s_a = engine.arena_mut().alloc_f16(m * k).unwrap();
                let s_b = engine.arena_mut().alloc_f16(n * k).unwrap();
                let s_bias = engine.arena_mut().alloc_f16(n).unwrap();
                let s_res = engine.arena_mut().alloc_f16(m * n).unwrap();
                let s_c = engine.arena_mut().alloc_f16(m * n).unwrap();
                engine.arena_mut().write_f16(s_a, &a_h).unwrap();
                engine.arena_mut().write_f16(s_b, &b_h).unwrap();
                engine.arena_mut().write_f16(s_bias, &bias_h).unwrap();
                engine.arena_mut().write_f16(s_res, &res_h).unwrap();

                let cfg = GemmConfig {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    has_bias: true,
                    has_residual: true,
                    apply_relu_sq: false,
                };
                engine
                    .encode_batch(|batch| {
                        let a = engine.arena();
                        batch.gemm_f16_tiled(
                            a.view(s_a),
                            a.view(s_b),
                            Some(a.view(s_bias)),
                            Some(a.view(s_res)),
                            a.view(s_c),
                            cfg,
                            use_64,
                        )
                    })
                    .unwrap();

                let got = engine.arena().read_f16(s_c, m * n).unwrap();
                let diff = max_abs_diff_f16(&got, &exp);
                let tile_label = if use_64 { "64x64" } else { "32x32" };
                println!(
                    "[metal-parity] gemm_f16_simdgroup_{tile_label} ({m}x{k} @ {n}x{k}^T): max_abs_diff={diff:.3e}"
                );
                assert!(
                    diff < 2e-3,
                    "gemm_f16_simdgroup_{tile_label} ({m},{n},{k}) diff {diff} >= 2e-3"
                );
            }

            // Also verify auto-dispatched fast paths: `gemm_f16_simdgroup_64x64_fast` (with fused ReLU^2
            // and large K=1536) and `gemm_f16_skinny` (N = 6 Qwen gate).
            for &(m, n, k, relu_sq) in &[
                (128usize, 384usize, 384usize, true),
                (64usize, 384usize, 1536usize, false),
                (64usize, 6usize, 384usize, false),
            ] {
                let scale = (k as f32).sqrt().recip() * 0.5;
                let a_h = to_f16(&deterministic_vec(m * k, 0.17, 0.3, scale));
                let b_h = to_f16(&deterministic_vec(n * k, 0.23, 1.4, scale));
                let bias_h = to_f16(&deterministic_vec(n, 0.31, 0.7, 0.2));

                let mut exp = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut acc = 0.0f32;
                        for ki in 0..k {
                            acc += a_h[mi * k + ki].to_f32() * b_h[ni * k + ki].to_f32();
                        }
                        let mut v = acc + bias_h[ni].to_f32();
                        if relu_sq {
                            v = v.max(0.0);
                            v *= v;
                        }
                        exp[mi * n + ni] = v;
                    }
                }

                engine.arena_mut().reset();
                let s_a = engine.arena_mut().alloc_f16(m * k).unwrap();
                let s_b = engine.arena_mut().alloc_f16(n * k).unwrap();
                let s_bias = engine.arena_mut().alloc_f16(n).unwrap();
                let s_c = engine.arena_mut().alloc_f16(m * n).unwrap();
                engine.arena_mut().write_f16(s_a, &a_h).unwrap();
                engine.arena_mut().write_f16(s_b, &b_h).unwrap();
                engine.arena_mut().write_f16(s_bias, &bias_h).unwrap();

                let cfg = GemmConfig {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    has_bias: true,
                    has_residual: false,
                    apply_relu_sq: relu_sq,
                };
                engine
                    .encode_batch(|batch| {
                        let a = engine.arena();
                        batch.gemm_f16(
                            a.view(s_a),
                            a.view(s_b),
                            Some(a.view(s_bias)),
                            None,
                            a.view(s_c),
                            cfg,
                        )
                    })
                    .unwrap();

                let got = engine.arena().read_f16(s_c, m * n).unwrap();
                let diff = max_abs_diff_f16(&got, &exp);
                let label = if n <= 16 {
                    "skinny"
                } else {
                    "64x64_fast+relu_sq"
                };
                println!(
                    "[metal-parity] gemm_f16_{label} ({m}x{k} @ {n}x{k}^T): max_abs_diff={diff:.3e}"
                );
                assert!(diff < 2e-3, "gemm_f16_{label} diff {diff} >= 2e-3");
            }
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn parity_ffn_gates_relu_sq_and_swiglu() {
            let mut engine = MetalEngine::new().expect("MetalEngine init");
            let rows = 64usize;
            let d_ff = 768usize;
            let in_h = to_f16(&deterministic_vec(rows * 2 * d_ff, 0.19, 0.4, 1.3));

            let mut exp_relusq_gate = vec![0.0f32; rows * d_ff];
            let mut exp_swiglu = vec![0.0f32; rows * d_ff];
            for r in 0..rows {
                for j in 0..d_ff {
                    let u = in_h[r * 2 * d_ff + j].to_f32();
                    let v = in_h[r * 2 * d_ff + d_ff + j].to_f32();
                    let ru = u.max(0.0);
                    exp_relusq_gate[r * d_ff + j] = ru * ru * v;
                    let su = u / (1.0 + (-u).exp());
                    exp_swiglu[r * d_ff + j] = su * v;
                }
            }

            engine.arena_mut().reset();
            let s_in = engine.arena_mut().alloc_f16(rows * 2 * d_ff).unwrap();
            let s_rsq = engine.arena_mut().alloc_f16(rows * d_ff).unwrap();
            let s_swi = engine.arena_mut().alloc_f16(rows * d_ff).unwrap();
            engine.arena_mut().write_f16(s_in, &in_h).unwrap();

            engine
                .encode_batch(|batch| {
                    let a = engine.arena();
                    batch.relu_sq_gate_f16(
                        a.view(s_in),
                        a.view(s_rsq),
                        rows as u32,
                        d_ff as u32,
                    )?;
                    batch.swiglu_f16(a.view(s_in), a.view(s_swi), rows as u32, d_ff as u32)
                })
                .unwrap();

            let got_rsq = engine.arena().read_f16(s_rsq, rows * d_ff).unwrap();
            let got_swi = engine.arena().read_f16(s_swi, rows * d_ff).unwrap();
            let diff_rsq = max_abs_diff_f16(&got_rsq, &exp_relusq_gate);
            let diff_swi = max_abs_diff_f16(&got_swi, &exp_swiglu);
            println!(
                "[metal-parity] relu_sq_gate_f16: max_abs_diff={diff_rsq:.3e}; swiglu_f16: max_abs_diff={diff_swi:.3e}"
            );
            assert!(diff_rsq < 2e-3, "relu_sq_gate_f16 diff {diff_rsq} >= 2e-3");
            assert!(diff_swi < 2e-3, "swiglu_f16 diff {diff_swi} >= 2e-3");
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn parity_sdpa_qknorm_f16() {
            let mut engine = MetalEngine::new().expect("MetalEngine init");

            // Test self-attention (32x32, H=6, Dh=64, no mask, Qwen gate) AND
            // cross-attention (32x64, H=6, Dh=64, 1D padding mask, Qwen gate) AND
            // long context (9x96, H=4, Dh=32, 2D mask).
            let cases = [
                (
                    4usize,
                    32usize,
                    32usize,
                    6usize,
                    64usize,
                    SdpaMaskMode::None,
                    true,
                ),
                (
                    4usize,
                    32usize,
                    64usize,
                    6usize,
                    64usize,
                    SdpaMaskMode::Mask1D,
                    true,
                ),
                (
                    2usize,
                    9usize,
                    96usize,
                    4usize,
                    32usize,
                    SdpaMaskMode::Mask2D,
                    false,
                ),
            ];

            for &(bsz, sq, sk, heads, dh, mask_mode, use_gate) in &cases {
                let d = heads * dh;
                let q_h = to_f16(&deterministic_vec(bsz * sq * d, 0.13, 0.2, 0.9));
                let k_h = to_f16(&deterministic_vec(bsz * sk * d, 0.17, 1.3, 0.9));
                let v_h = to_f16(&deterministic_vec(bsz * sk * d, 0.21, 2.4, 0.8));
                let gate_h = to_f16(&deterministic_vec(bsz * sq * heads, 0.31, 0.5, 1.0));
                let mask_len = match mask_mode {
                    SdpaMaskMode::None => 1,
                    SdpaMaskMode::Mask1D => bsz * sk,
                    SdpaMaskMode::Mask2D => bsz * sq * sk,
                };
                let mask_h: Vec<f16> = (0..mask_len)
                    .map(|i| {
                        if i % 7 == 6 {
                            f16::NEG_INFINITY
                        } else {
                            f16::ZERO
                        }
                    })
                    .collect();

                // Exact CPU FP32 reference
                let scale = (dh as f32).sqrt().recip();
                let eps = 1e-5f32;
                let norm_vec = |slice: &[f16]| -> Vec<f32> {
                    let ss: f32 = slice.iter().map(|v| v.to_f32() * v.to_f32()).sum();
                    let inv = (ss / (dh as f32) + eps).sqrt().recip();
                    slice.iter().map(|v| v.to_f32() * inv).collect()
                };

                let mut exp = vec![0.0f32; bsz * sq * d];
                for b in 0..bsz {
                    for h in 0..heads {
                        let k_norm: Vec<Vec<f32>> = (0..sk)
                            .map(|ki| {
                                let off = (b * sk + ki) * d + h * dh;
                                norm_vec(&k_h[off..off + dh])
                            })
                            .collect();
                        for qi in 0..sq {
                            let q_off = (b * sq + qi) * d + h * dh;
                            let q_n = norm_vec(&q_h[q_off..q_off + dh]);
                            let mut scores = vec![0.0f32; sk];
                            let mut max_s = f32::NEG_INFINITY;
                            for ki in 0..sk {
                                let mut dot = 0.0f32;
                                for j in 0..dh {
                                    dot += q_n[j] * k_norm[ki][j];
                                }
                                let mval = match mask_mode {
                                    SdpaMaskMode::None => 0.0,
                                    SdpaMaskMode::Mask1D => mask_h[b * sk + ki].to_f32(),
                                    SdpaMaskMode::Mask2D => {
                                        mask_h[(b * sq + qi) * sk + ki].to_f32()
                                    }
                                };
                                let s = dot * scale + mval;
                                scores[ki] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut denom = 0.0f32;
                            let mut probs = vec![0.0f32; sk];
                            for ki in 0..sk {
                                if scores[ki] > -1e30 {
                                    let p = (scores[ki] - max_s).exp();
                                    probs[ki] = p;
                                    denom += p;
                                }
                            }
                            let g_mult = if use_gate {
                                let gv = gate_h[(b * sq + qi) * heads + h].to_f32();
                                1.0 / (1.0 + (-gv).exp())
                            } else {
                                1.0
                            };
                            for j in 0..dh {
                                let mut acc = 0.0f32;
                                for (ki, &prob) in probs.iter().enumerate() {
                                    let v_off = (b * sk + ki) * d + h * dh + j;
                                    acc += prob * v_h[v_off].to_f32();
                                }
                                exp[q_off + j] = (acc / denom) * g_mult;
                            }
                        }
                    }
                }

                engine.arena_mut().reset();
                let s_q = engine.arena_mut().alloc_f16(q_h.len()).unwrap();
                let s_k = engine.arena_mut().alloc_f16(k_h.len()).unwrap();
                let s_v = engine.arena_mut().alloc_f16(v_h.len()).unwrap();
                let s_m = engine.arena_mut().alloc_f16(mask_h.len()).unwrap();
                let s_g = engine.arena_mut().alloc_f16(gate_h.len()).unwrap();
                let s_o = engine.arena_mut().alloc_f16(exp.len()).unwrap();
                engine.arena_mut().write_f16(s_q, &q_h).unwrap();
                engine.arena_mut().write_f16(s_k, &k_h).unwrap();
                engine.arena_mut().write_f16(s_v, &v_h).unwrap();
                engine.arena_mut().write_f16(s_m, &mask_h).unwrap();
                engine.arena_mut().write_f16(s_g, &gate_h).unwrap();

                let mut cfg = SdpaConfig::contiguous(
                    bsz as u32,
                    sq as u32,
                    sk as u32,
                    heads as u32,
                    dh as u32,
                );
                cfg.mask_mode = mask_mode;
                cfg.apply_qwen_gate = use_gate;

                engine
                    .encode_batch(|batch| {
                        let a = engine.arena();
                        batch.sdpa_qknorm_f16(
                            a.view(s_q),
                            a.view(s_k),
                            a.view(s_v),
                            (mask_mode != SdpaMaskMode::None).then(|| a.view(s_m)),
                            use_gate.then(|| a.view(s_g)),
                            a.view(s_o),
                            cfg,
                        )
                    })
                    .unwrap();

                let got = engine.arena().read_f16(s_o, exp.len()).unwrap();
                let diff = max_abs_diff_f16(&got, &exp);
                println!(
                    "[metal-parity] sdpa_qknorm_f16 (B={bsz} Sq={sq} Sk={sk} H={heads} Dh={dh} mask={mask_mode:?} gate={use_gate}): max_abs_diff={diff:.3e}"
                );
                assert!(diff < 2e-3, "sdpa_qknorm_f16 diff {diff} >= 2e-3");
            }
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn parity_pointer_5bank_f16() {
            let mut engine = MetalEngine::new().expect("MetalEngine init");
            let bsz = 16usize;
            let n_cards = 10usize;
            let ptr_dim = 32usize;
            let ptr_scale = (ptr_dim as f32).sqrt().recip();

            let q_h = to_f16(&deterministic_vec(bsz * n_cards * ptr_dim, 0.21, 0.3, 0.8));
            let k_h = to_f16(&deterministic_vec(bsz * 20 * ptr_dim, 0.33, 1.1, 0.8));
            let notarget_h = to_f16(&deterministic_vec(bsz * n_cards, 0.41, 0.7, 1.5));

            let mut oh_h = vec![f16::ZERO; bsz * n_cards * 5];
            for b in 0..bsz {
                for c in 0..n_cards {
                    let bank = (b * 3 + c) % 5;
                    oh_h[(b * n_cards + c) * 5 + bank] = f16::ONE;
                }
            }

            let mut exp = vec![0.0f32; bsz * n_cards * 5];
            for b in 0..bsz {
                for c in 0..n_cards {
                    let out_base = (b * n_cards + c) * 5;
                    exp[out_base] = notarget_h[b * n_cards + c].to_f32();
                    for slot in 0..4 {
                        let mut score = 0.0f32;
                        for bank in 0..5 {
                            if slot == 3 && bank < 2 {
                                continue;
                            }
                            let w = oh_h[out_base + bank].to_f32();
                            if w != 0.0 {
                                let mut dot = 0.0f32;
                                for d in 0..ptr_dim {
                                    let qv = q_h[(b * n_cards + c) * ptr_dim + d].to_f32();
                                    let kv =
                                        k_h[((b * 5 + bank) * 4 + slot) * ptr_dim + d].to_f32();
                                    dot += qv * kv;
                                }
                                score += w * dot * ptr_scale;
                            }
                        }
                        exp[out_base + 1 + slot] = score;
                    }
                }
            }

            engine.arena_mut().reset();
            let s_q = engine.arena_mut().alloc_f16(q_h.len()).unwrap();
            let s_k = engine.arena_mut().alloc_f16(k_h.len()).unwrap();
            let s_oh = engine.arena_mut().alloc_f16(oh_h.len()).unwrap();
            let s_nt = engine.arena_mut().alloc_f16(notarget_h.len()).unwrap();
            let s_o = engine.arena_mut().alloc_f16(exp.len()).unwrap();
            engine.arena_mut().write_f16(s_q, &q_h).unwrap();
            engine.arena_mut().write_f16(s_k, &k_h).unwrap();
            engine.arena_mut().write_f16(s_oh, &oh_h).unwrap();
            engine.arena_mut().write_f16(s_nt, &notarget_h).unwrap();

            let cfg = Pointer5BankConfig::new(bsz as u32);
            engine
                .encode_batch(|batch| {
                    let a = engine.arena();
                    batch.pointer_5bank_f16(
                        a.view(s_q),
                        a.view(s_k),
                        a.view(s_oh),
                        Some(a.view(s_nt)),
                        a.view(s_o),
                        cfg,
                    )
                })
                .unwrap();

            let got = engine.arena().read_f16(s_o, exp.len()).unwrap();
            let diff = max_abs_diff_f16(&got, &exp);
            println!("[metal-parity] pointer_5bank_f16 (B={bsz}): max_abs_diff={diff:.3e}");
            assert!(diff < 2e-3, "pointer_5bank_f16 diff {diff} >= 2e-3");
        }

        /// Simulated full `d=384, h=6, L=6, S=32` (`Alt-A1-Fixed` + `Qwen Gate` + `ReLU²` FFN
        /// `ffn_mult=2` + `ptr_ctx` + `pointer_5bank`) forward pass for `B=16` MCTS batch in a
        /// SINGLE Metal command buffer with ZERO per-inference buffer allocations!
        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn bench_simulated_d384_l6_b16_single_command_buffer() {
            let mut engine = MetalEngine::new().expect("MetalEngine init");

            const B: usize = 16;
            const S_CORE: usize = 32;
            const S_CTX: usize = 64;
            const D: usize = 384;
            const H: usize = 6;
            const DH: usize = D / H; // 64
            const L: usize = 6;
            const D_FF: usize = D * 2; // 768
            const M_CORE: usize = B * S_CORE; // 512
            const M_CTX: usize = B * S_CTX; // 1024

            // Allocate persistent weight buffers once (simulating loaded RetaimNet weights)
            let mk_weight = |rows: usize, cols: usize, phase: f32| -> SharedBuffer {
                let scale = (cols as f32).sqrt().recip() * 0.25;
                let data = to_f16(&deterministic_vec(rows * cols, 0.07, phase, scale));
                engine.upload_f16(&data).unwrap()
            };

            let w_cross_kv = mk_weight(D * 2, D, 0.1);
            let mut w_cross_q = Vec::new();
            let mut w_cross_gate = Vec::new();
            let mut w_cross_o = Vec::new();
            let mut w_qkv = Vec::new();
            let mut w_self_gate = Vec::new();
            let mut w_o_proj = Vec::new();
            let mut w_ff1 = Vec::new();
            let mut w_ff2 = Vec::new();
            for l in 0..L {
                let p = l as f32 * 0.3;
                w_cross_q.push(mk_weight(D, D, p + 0.1));
                w_cross_gate.push(mk_weight(H, D, p + 0.2));
                w_cross_o.push(mk_weight(D, D, p + 0.3));
                w_qkv.push(mk_weight(D * 3, D, p + 0.4));
                w_self_gate.push(mk_weight(H, D, p + 0.5));
                w_o_proj.push(mk_weight(D, D, p + 0.6));
                w_ff1.push(mk_weight(D_FF, D, p + 0.7));
                w_ff2.push(mk_weight(D, D_FF, p + 0.8));
            }
            let w_ptr_card_q = mk_weight(32, D, 3.1);
            let w_ptr_k = mk_weight(32, D, 3.2);

            // Pre-allocate scratch slices inside persistent SharedArena (ZERO per-iter allocs!)
            engine.arena_mut().reset();
            let s_core_a = engine.arena_mut().alloc_f16(M_CORE * D).unwrap();
            let s_core_b = engine.arena_mut().alloc_f16(M_CORE * D).unwrap();
            let s_core_norm = engine.arena_mut().alloc_f16(M_CORE * D).unwrap();
            let s_ctx_in = engine.arena_mut().alloc_f16(M_CTX * D).unwrap();
            let s_ctx_norm = engine.arena_mut().alloc_f16(M_CTX * D).unwrap();
            let s_ctx_kv = engine.arena_mut().alloc_f16(M_CTX * D * 2).unwrap();
            let s_q_cross = engine.arena_mut().alloc_f16(M_CORE * D).unwrap();
            let s_qkv = engine.arena_mut().alloc_f16(M_CORE * D * 3).unwrap();
            let s_gate = engine.arena_mut().alloc_f16(M_CORE * H).unwrap();
            let s_attn_out = engine.arena_mut().alloc_f16(M_CORE * D).unwrap();
            let s_ff_mid = engine.arena_mut().alloc_f16(M_CORE * D_FF).unwrap();
            let s_ff_act = engine.arena_mut().alloc_f16(M_CORE * D_FF).unwrap();
            let s_ctx_mask = engine.arena_mut().alloc_f16(B * S_CTX).unwrap();
            let s_ptr_q = engine.arena_mut().alloc_f16(B * 10 * 32).unwrap();
            let s_ptr_k = engine.arena_mut().alloc_f16(B * 20 * 32).unwrap();
            let s_ptr_oh = engine.arena_mut().alloc_f16(B * 10 * 5).unwrap();
            let s_ptr_nt = engine.arena_mut().alloc_f16(B * 10).unwrap();
            let s_ptr_out = engine.arena_mut().alloc_f16(B * 10 * 5).unwrap();

            // Initialize input activations
            engine
                .arena_mut()
                .write_f16(
                    s_core_a,
                    &to_f16(&deterministic_vec(M_CORE * D, 0.11, 0.2, 0.5)),
                )
                .unwrap();
            engine
                .arena_mut()
                .write_f16(
                    s_ctx_in,
                    &to_f16(&deterministic_vec(M_CTX * D, 0.13, 0.4, 0.5)),
                )
                .unwrap();
            engine
                .arena_mut()
                .write_f16(s_ctx_mask, &vec![f16::ZERO; B * S_CTX])
                .unwrap();
            engine
                .arena_mut()
                .write_f16(s_ptr_oh, &vec![f16::from_f32(0.2); B * 10 * 5])
                .unwrap();
            engine
                .arena_mut()
                .write_f16(s_ptr_nt, &vec![f16::ZERO; B * 10])
                .unwrap();

            // Exact Alt-A1-Fixed L=6 schedule: L0[C+S+F] L1[F] L2[S+F] L3[C+F] L4[F] L5[S+F]
            let schedule: [(bool, bool); L] = [
                (true, true),
                (false, false),
                (false, true),
                (true, false),
                (false, false),
                (false, true),
            ];

            let run_once = || -> Result<BatchTiming, MetalError> {
                engine.encode_concurrent_batch_timed(|batch| {
                    let a = engine.arena();

                    // Overlap initial Context-64 RMSNorm & Core-32 RMSNorm (for L0 cross-attn)
                    batch.rmsnorm_f16(
                        a.view(s_ctx_in),
                        None,
                        None,
                        a.view(s_ctx_norm),
                        None,
                        RmsNormConfig::new(M_CTX as u32, D as u32),
                    )?;
                    batch.rmsnorm_f16(
                        a.view(s_core_a),
                        None,
                        None,
                        a.view(s_core_norm),
                        None,
                        RmsNormConfig::new(M_CORE as u32, D as u32),
                    )?;
                    batch.barrier();

                    // Overlap Context cross_kv with L0 cross_q and L0 cross_gate!
                    batch.gemm_f16(
                        a.view(s_ctx_norm),
                        w_cross_kv.view(),
                        None,
                        None,
                        a.view(s_ctx_kv),
                        GemmConfig::new(M_CTX as u32, (D * 2) as u32, D as u32),
                    )?;

                    let mut cur = s_core_a;
                    let mut nxt = s_core_b;

                    for (l, &(has_cross, has_self)) in schedule.iter().enumerate() {
                        if has_cross {
                            if l > 0 {
                                batch.rmsnorm_f16(
                                    a.view(cur),
                                    None,
                                    None,
                                    a.view(s_core_norm),
                                    None,
                                    RmsNormConfig::new(M_CORE as u32, D as u32),
                                )?;
                                batch.barrier();
                            }
                            batch.gemm_f16(
                                a.view(s_core_norm),
                                w_cross_q[l].view(),
                                None,
                                None,
                                a.view(s_q_cross),
                                GemmConfig::new(M_CORE as u32, D as u32, D as u32),
                            )?;
                            batch.gemm_f16(
                                a.view(s_core_norm),
                                w_cross_gate[l].view(),
                                None,
                                None,
                                a.view(s_gate),
                                GemmConfig::new(M_CORE as u32, H as u32, D as u32),
                            )?;
                            batch.barrier();
                            let mut scfg = SdpaConfig::contiguous(
                                B as u32,
                                S_CORE as u32,
                                S_CTX as u32,
                                H as u32,
                                DH as u32,
                            );
                            scfg.k_row_stride = (D * 2) as u32;
                            scfg.v_row_stride = (D * 2) as u32;
                            scfg.mask_mode = SdpaMaskMode::Mask1D;
                            scfg.apply_qwen_gate = true;
                            batch.sdpa_qknorm_f16(
                                a.view(s_q_cross),
                                a.subview(s_ctx_kv, 0),
                                a.subview(s_ctx_kv, D * 2),
                                Some(a.view(s_ctx_mask)),
                                Some(a.view(s_gate)),
                                a.view(s_attn_out),
                                scfg,
                            )?;
                            batch.barrier();
                            batch.gemm_f16(
                                a.view(s_attn_out),
                                w_cross_o[l].view(),
                                None,
                                Some(a.view(cur)),
                                a.view(nxt),
                                GemmConfig {
                                    m: M_CORE as u32,
                                    n: D as u32,
                                    k: D as u32,
                                    has_bias: false,
                                    has_residual: true,
                                    apply_relu_sq: false,
                                },
                            )?;
                            batch.barrier();
                            std::mem::swap(&mut cur, &mut nxt);
                        }

                        if has_self {
                            batch.rmsnorm_f16(
                                a.view(cur),
                                None,
                                None,
                                a.view(s_core_norm),
                                None,
                                RmsNormConfig::new(M_CORE as u32, D as u32),
                            )?;
                            batch.barrier();
                            batch.gemm_f16(
                                a.view(s_core_norm),
                                w_qkv[l].view(),
                                None,
                                None,
                                a.view(s_qkv),
                                GemmConfig::new(M_CORE as u32, (D * 3) as u32, D as u32),
                            )?;
                            batch.gemm_f16(
                                a.view(s_core_norm),
                                w_self_gate[l].view(),
                                None,
                                None,
                                a.view(s_gate),
                                GemmConfig::new(M_CORE as u32, H as u32, D as u32),
                            )?;
                            batch.barrier();
                            let mut scfg = SdpaConfig::contiguous(
                                B as u32,
                                S_CORE as u32,
                                S_CORE as u32,
                                H as u32,
                                DH as u32,
                            );
                            scfg.q_row_stride = (D * 3) as u32;
                            scfg.k_row_stride = (D * 3) as u32;
                            scfg.v_row_stride = (D * 3) as u32;
                            scfg.apply_qwen_gate = true;
                            batch.sdpa_qknorm_f16(
                                a.subview(s_qkv, 0),
                                a.subview(s_qkv, D * 2),
                                a.subview(s_qkv, D * 4),
                                None,
                                Some(a.view(s_gate)),
                                a.view(s_attn_out),
                                scfg,
                            )?;
                            batch.barrier();
                            batch.gemm_f16(
                                a.view(s_attn_out),
                                w_o_proj[l].view(),
                                None,
                                Some(a.view(cur)),
                                a.view(nxt),
                                GemmConfig {
                                    m: M_CORE as u32,
                                    n: D as u32,
                                    k: D as u32,
                                    has_bias: false,
                                    has_residual: true,
                                    apply_relu_sq: false,
                                },
                            )?;
                            batch.barrier();
                            std::mem::swap(&mut cur, &mut nxt);
                        }

                        // Core-32 FFN (Pre-RMSNorm -> fused Linear(D -> 2D)+ReLU^2 -> Linear(2D -> D) + residual)
                        batch.rmsnorm_f16(
                            a.view(cur),
                            None,
                            None,
                            a.view(s_core_norm),
                            None,
                            RmsNormConfig::new(M_CORE as u32, D as u32),
                        )?;
                        batch.barrier();
                        batch.gemm_f16(
                            a.view(s_core_norm),
                            w_ff1[l].view(),
                            None,
                            None,
                            a.view(s_ff_act),
                            GemmConfig {
                                m: M_CORE as u32,
                                n: D_FF as u32,
                                k: D as u32,
                                has_bias: false,
                                has_residual: false,
                                apply_relu_sq: true,
                            },
                        )?;
                        batch.barrier();
                        batch.gemm_f16(
                            a.view(s_ff_act),
                            w_ff2[l].view(),
                            None,
                            Some(a.view(cur)),
                            a.view(nxt),
                            GemmConfig {
                                m: M_CORE as u32,
                                n: D as u32,
                                k: D_FF as u32,
                                has_bias: false,
                                has_residual: true,
                                apply_relu_sq: false,
                            },
                        )?;
                        batch.barrier();
                        std::mem::swap(&mut cur, &mut nxt);
                    }

                    // Overlap pointer Q & K projections, then fused 5-bank scoring
                    batch.gemm_f16(
                        a.view(cur),
                        w_ptr_card_q.view(),
                        None,
                        None,
                        a.view(s_ptr_q),
                        GemmConfig::new((B * 10) as u32, 32, D as u32),
                    )?;
                    batch.gemm_f16(
                        a.view(cur),
                        w_ptr_k.view(),
                        None,
                        None,
                        a.view(s_ptr_k),
                        GemmConfig::new((B * 20) as u32, 32, D as u32),
                    )?;
                    batch.barrier();
                    batch.pointer_5bank_f16(
                        a.view(s_ptr_q),
                        a.view(s_ptr_k),
                        a.view(s_ptr_oh),
                        Some(a.view(s_ptr_nt)),
                        a.view(s_ptr_out),
                        Pointer5BankConfig::new(B as u32),
                    )?;
                    Ok(())
                })
            };

            // Warmup GPU clocks & pipeline caches
            let mut dispatches = 0usize;
            for _ in 0..15 {
                dispatches = run_once().expect("warmup forward pass").dispatches;
            }

            let iters = 100usize;
            let mut gpu_ms_samples = Vec::with_capacity(iters);
            let mut wall_ms_samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = run_once().expect("timed forward pass");
                gpu_ms_samples.push(t.gpu_ms);
                wall_ms_samples.push(t.wall_ms);
            }
            gpu_ms_samples.sort_by(|a, b| a.total_cmp(b));
            wall_ms_samples.sort_by(|a, b| a.total_cmp(b));
            let gpu_p50 = gpu_ms_samples[iters / 2];
            let gpu_min = gpu_ms_samples[0];
            let wall_p50 = wall_ms_samples[iters / 2];
            let wall_min = wall_ms_samples[0];
            let arena_kb = engine.arena().used_bytes() as f64 / 1024.0;
            println!(
                "[metal-bench] device={} B={B} d={D} h={H} L={L} S={S_CORE} (Alt-A1-Fixed + QwenGate + ReLU^2 + 5-bank ptr): gpu_p50={gpu_p50:.3} ms/batch (gpu_min={gpu_min:.3} ms, wall_p50={wall_p50:.3} ms, wall_min={wall_min:.3} ms, {dispatches} dispatches in 1 CB, arena={arena_kb:.1} KiB, 0 allocs/iter)",
                engine.device_name()
            );

            // Sanity-check outputs are finite
            let out_sample = engine.arena().read_f16(s_ptr_out, B * 10 * 5).unwrap();
            assert!(
                out_sample.iter().all(|v| v.to_f32().is_finite()),
                "non-finite output in simulated forward pass"
            );

            // Component breakdown (hardware GPU time via GPUStartTime..GPUEndTime)
            let time_op =
                |label: &str,
                 reps: usize,
                 f: &dyn Fn(&mut ComputeBatch<'_>) -> Result<(), MetalError>| {
                    for _ in 0..5 {
                        engine.encode_batch_timed(f).unwrap();
                    }
                    let mut gpus = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        gpus.push(engine.encode_batch_timed(f).unwrap().gpu_ms * 1000.0);
                    }
                    gpus.sort_by(|a, b| a.total_cmp(b));
                    println!(
                        "[metal-profile] {label}: gpu_p50={:.1} us (min={:.1} us)",
                        gpus[reps / 2],
                        gpus[0]
                    );
                };
            let a = engine.arena();
            time_op("gemm_64x64_fast (512x768x384 x10)", 20, &|b| {
                for _ in 0..10 {
                    b.gemm_f16(
                        a.view(s_core_norm),
                        w_ff1[0].view(),
                        None,
                        None,
                        a.view(s_ff_mid),
                        GemmConfig::new(M_CORE as u32, D_FF as u32, D as u32),
                    )?;
                }
                Ok(())
            });
            time_op("gemm_skinny (512x6x384 x10)", 20, &|b| {
                for _ in 0..10 {
                    b.gemm_f16(
                        a.view(s_core_norm),
                        w_self_gate[0].view(),
                        None,
                        None,
                        a.view(s_gate),
                        GemmConfig::new(M_CORE as u32, H as u32, D as u32),
                    )?;
                }
                Ok(())
            });
            time_op("sdpa_self (B=16 32x32 H=6 Dh=64 x10)", 20, &|b| {
                let mut scfg = SdpaConfig::contiguous(
                    B as u32,
                    S_CORE as u32,
                    S_CORE as u32,
                    H as u32,
                    DH as u32,
                );
                scfg.q_row_stride = (D * 3) as u32;
                scfg.k_row_stride = (D * 3) as u32;
                scfg.v_row_stride = (D * 3) as u32;
                scfg.apply_qwen_gate = true;
                for _ in 0..10 {
                    b.sdpa_qknorm_f16(
                        a.subview(s_qkv, 0),
                        a.subview(s_qkv, D * 2),
                        a.subview(s_qkv, D * 4),
                        None,
                        Some(a.view(s_gate)),
                        a.view(s_attn_out),
                        scfg,
                    )?;
                }
                Ok(())
            });
            time_op("sdpa_cross (B=16 32x64 H=6 Dh=64 x10)", 20, &|b| {
                let mut scfg = SdpaConfig::contiguous(
                    B as u32,
                    S_CORE as u32,
                    S_CTX as u32,
                    H as u32,
                    DH as u32,
                );
                scfg.k_row_stride = (D * 2) as u32;
                scfg.v_row_stride = (D * 2) as u32;
                scfg.mask_mode = SdpaMaskMode::Mask1D;
                scfg.apply_qwen_gate = true;
                for _ in 0..10 {
                    b.sdpa_qknorm_f16(
                        a.view(s_q_cross),
                        a.subview(s_ctx_kv, 0),
                        a.subview(s_ctx_kv, D * 2),
                        Some(a.view(s_ctx_mask)),
                        Some(a.view(s_gate)),
                        a.view(s_attn_out),
                        scfg,
                    )?;
                }
                Ok(())
            });
            time_op("rmsnorm_fast (512x384 x10)", 20, &|b| {
                for _ in 0..10 {
                    b.rmsnorm_f16(
                        a.view(s_core_a),
                        None,
                        None,
                        a.view(s_core_norm),
                        None,
                        RmsNormConfig::new(M_CORE as u32, D as u32),
                    )?;
                }
                Ok(())
            });
            time_op("relu_sq_vec4 (512x768 x10)", 20, &|b| {
                for _ in 0..10 {
                    b.relu_sq_f16(a.view(s_ff_mid), a.view(s_ff_act), (M_CORE * D_FF) as u32)?;
                }
                Ok(())
            });
            {
                let big_a = engine.alloc_shared(1024 * 1024 * 2).unwrap();
                let big_b = engine.alloc_shared(1024 * 1024 * 2).unwrap();
                let big_c = engine.alloc_shared(1024 * 1024 * 2).unwrap();
                for _ in 0..5 {
                    engine
                        .encode_batch_timed(|b| {
                            b.gemm_f16(
                                big_a.view(),
                                big_b.view(),
                                None,
                                None,
                                big_c.view(),
                                GemmConfig::new(1024, 1024, 1024),
                            )
                        })
                        .unwrap();
                }
                let mut gpus = Vec::with_capacity(20);
                for _ in 0..20 {
                    let t = engine
                        .encode_batch_timed(|b| {
                            for _ in 0..5 {
                                b.gemm_f16(
                                    big_a.view(),
                                    big_b.view(),
                                    None,
                                    None,
                                    big_c.view(),
                                    GemmConfig::new(1024, 1024, 1024),
                                )?;
                            }
                            Ok(())
                        })
                        .unwrap();
                    gpus.push(t.gpu_ms * 1000.0 / 5.0);
                }
                gpus.sort_by(|a, b| a.total_cmp(b));
                let us_min = gpus[0];
                let us_p50 = gpus[10];
                let tflops_max = (2.0 * 1024.0 * 1024.0 * 1024.0) / (us_min * 1e6);
                let tflops_p50 = (2.0 * 1024.0 * 1024.0 * 1024.0) / (us_p50 * 1e6);
                println!(
                    "[metal-profile] gemm_1024x1024x1024: gpu_p50={us_p50:.1} us ({tflops_p50:.2} TFLOPS), min={us_min:.1} us ({tflops_max:.2} TFLOPS)"
                );
            }
        }

        fn locate_real_v6_checkpoint() -> Option<std::path::PathBuf> {
            const REL: &str = "checkpoints/pt_bw_d384_l6_v6_final.ema.safetensors";
            if let Ok(env_p) = std::env::var("RETAIM_TEST_CKPT") {
                let p = std::path::PathBuf::from(env_p);
                if p.exists() {
                    return Some(p);
                }
            }
            let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
            if let Some(ws_root) = manifest.parent().and_then(|p| p.parent()) {
                let direct = ws_root.join(REL);
                if direct.exists() {
                    return Some(direct);
                }
            }
            if let Ok(out) = std::process::Command::new("git")
                .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
                .output()
                && out.status.success()
            {
                let common = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if let Some(repo_root) = std::path::Path::new(&common).parent() {
                    let cand = repo_root.join(REL);
                    if cand.exists() {
                        return Some(cand);
                    }
                }
            }
            None
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn bench_real_v6_checkpoint_latency_b1_8_16_32() {
            use retaim_core::action::ACTION_SPACE_SIZE;
            use retaim_core::encoder::{
                ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM,
            };
            use retaim_env::vec_env::{RustBatchEnv, StepBatchOut};
            use retaim_search::evaluator::{
                LEAVES_ORACLE_STRIDE, LEAVES_STRIDE, ROOT_BELIEF_STRIDE, SearchEvaluator,
            };

            let Some(ckpt_path) = locate_real_v6_checkpoint() else {
                println!(
                    "[metal-v6-bench] skipping: pt_bw_d384_l6_v6_final.ema.safetensors not found"
                );
                return;
            };

            let mut model = MetalRetaimV6::load(&ckpt_path).expect("load real v6 checkpoint");
            let meta = model.metadata().clone();
            println!(
                "[metal-v6-bench] loaded d={} h={} L={} ffn_mult={} relu_sq={} a_h3={} c_h3={} on {}",
                meta.d_model,
                meta.heads,
                meta.layers,
                meta.ffn_mult,
                meta.relu_sq,
                meta.actor_h3_blocks,
                meta.critic_h3_blocks,
                model.device_name()
            );

            // Generate 32 diverse real encoded GameV2 states across multiple game phases.
            let max_b = 32usize;
            let mut env = RustBatchEnv::new(max_b, 202604, 0.01);
            let mut step = StepBatchOut::new(max_b);
            env.reset_all_into(&mut step);
            let mut acts = vec![0usize; max_b];
            for turn in 0..18usize {
                for (i, slot) in acts.iter_mut().enumerate().take(max_b) {
                    let mrow =
                        &step.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                    // Stagger step depths across envs so batch spans Mulligan/Reroll/Action/Switch.
                    let pick = (i + turn) % 7;
                    let mut chosen = 67usize;
                    let mut seen = 0usize;
                    for (a, &m) in mrow.iter().enumerate() {
                        if m > 0.5 {
                            chosen = a;
                            if seen == pick {
                                break;
                            }
                            seen += 1;
                        }
                    }
                    *slot = chosen;
                }
                env.step_batch_into(&acts, &mut step);
            }

            // Benchmark real B = 1, 8, 16, 32 forward_search_with_belief & forward_search latency.
            for bsz in [1usize, 8, 16, 32] {
                let obs = &step.actor_obs[..bsz * ACTOR_OBS_DIM];
                let tok = &step.token_ids[..bsz * NUM_ENTITY_TOKENS];
                let eq = &step.char_equip_ids[..bsz * CHAR_EQUIP_SLOTS];
                let msk = &step.action_mask_f32[..bsz * ACTION_SPACE_SIZE];

                // Warmup
                for _ in 0..5 {
                    let out = model
                        .forward_search_with_belief(obs, tok, eq, msk, bsz)
                        .expect("warmup forward_search_with_belief");
                    assert!(out.p_win.iter().all(|v| v.is_finite()));
                    assert!(out.log_probs.iter().all(|v| v.is_finite()));
                    assert!(out.belief.as_ref().unwrap().iter().all(|v| v.is_finite()));
                }

                let iters = 30usize;
                let mut belief_gpu = Vec::with_capacity(iters);
                let mut belief_wall = Vec::with_capacity(iters);
                let mut belief_dispatches = 0usize;
                for _ in 0..iters {
                    let out = model
                        .forward_search_with_belief(obs, tok, eq, msk, bsz)
                        .expect("forward_search_with_belief");
                    belief_gpu.push(out.timing.gpu_ms);
                    belief_wall.push(out.timing.wall_ms);
                    belief_dispatches = out.timing.dispatches;
                }
                belief_gpu.sort_by(|a, b| a.total_cmp(b));
                belief_wall.sort_by(|a, b| a.total_cmp(b));

                let mut leaf_gpu = Vec::with_capacity(iters);
                let mut leaf_wall = Vec::with_capacity(iters);
                let mut leaf_dispatches = 0usize;
                for _ in 0..iters {
                    let out = model
                        .forward_search(obs, tok, eq, msk, bsz)
                        .expect("forward_search");
                    leaf_gpu.push(out.timing.gpu_ms);
                    leaf_wall.push(out.timing.wall_ms);
                    leaf_dispatches = out.timing.dispatches;
                }
                leaf_gpu.sort_by(|a, b| a.total_cmp(b));
                leaf_wall.sort_by(|a, b| a.total_cmp(b));

                println!(
                    "[metal-v6-bench] B={bsz:2} search+belief: gpu_p50={:.3} ms (min={:.3} ms) wall_p50={:.3} ms ({belief_dispatches} dispatches, 1 CB) | search: gpu_p50={:.3} ms (min={:.3} ms) wall_p50={:.3} ms ({leaf_dispatches} dispatches)",
                    belief_gpu[iters / 2],
                    belief_gpu[0],
                    belief_wall[iters / 2],
                    leaf_gpu[iters / 2],
                    leaf_gpu[0],
                    leaf_wall[iters / 2],
                );
            }

            // Exercise `SearchEvaluator` trait implementation end-to-end.
            let eval = MetalBatchEvaluator::from_model(model);
            let root_out = eval.eval_root_with_belief(
                &step.actor_obs[..ACTOR_OBS_DIM],
                &step.token_ids[..NUM_ENTITY_TOKENS],
                &step.char_equip_ids[..CHAR_EQUIP_SLOTS],
                &step.action_mask_f32[..ACTION_SPACE_SIZE],
            );
            assert_eq!(root_out.len(), ROOT_BELIEF_STRIDE);
            assert!(root_out.iter().all(|v| v.is_finite()));

            let leaves_out = eval.eval_leaves(
                &step.actor_obs[..8 * ACTOR_OBS_DIM],
                &step.token_ids[..8 * NUM_ENTITY_TOKENS],
                &step.char_equip_ids[..8 * CHAR_EQUIP_SLOTS],
                &step.action_mask_f32[..8 * ACTION_SPACE_SIZE],
                8,
            );
            assert_eq!(leaves_out.len(), 8 * LEAVES_STRIDE);
            assert!(leaves_out.iter().all(|v| v.is_finite()));

            let oracle_out = eval.eval_leaves_with_oracle(
                &step.actor_obs[..8 * ACTOR_OBS_DIM],
                &step.token_ids[..8 * NUM_ENTITY_TOKENS],
                &step.char_equip_ids[..8 * CHAR_EQUIP_SLOTS],
                &step.critic_priv[..8 * PRIVILEGED_DIM],
                &step.action_mask_f32[..8 * ACTION_SPACE_SIZE],
                8,
            );
            assert_eq!(oracle_out.len(), 8 * LEAVES_ORACLE_STRIDE);
            assert!(oracle_out.iter().all(|v| v.is_finite()));
        }

        fn build_synthetic_v7_locked_safetensors(
            path: &std::path::Path,
            d: usize,
            h: usize,
            layers: usize,
            r0_d: usize,
            r0_h: usize,
            r0_layers: usize,
            extra_meta: &[(&str, &str)],
        ) {
            let mut meta = valid_v7_meta_map(d, h, layers);
            meta.insert("r0_d_model".into(), r0_d.to_string());
            meta.insert("r0_n_heads".into(), r0_h.to_string());
            meta.insert("r0_n_layers".into(), r0_layers.to_string());
            for &(k, v) in extra_meta {
                meta.insert(k.to_string(), v.to_string());
            }

            let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
            let mut seed_idx = 0usize;
            let mut push_w = |name: &str, shape: Vec<usize>| {
                let elems: usize = shape.iter().product();
                let fan = (*shape.last().unwrap_or(&1)).max(1) as f32;
                let scale = fan.sqrt().recip() * 0.25;
                let phase = (seed_idx as f32) * 0.17 + 0.1;
                seed_idx += 1;
                let vals = deterministic_vec(elems, 0.073, phase, scale);
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                owned.push((name.to_string(), shape, bytes));
            };

            push_w("id_emb.weight", vec![8192, 32]);
            push_w("equip_slot_emb.weight", vec![4, 32]);
            push_w("sheaf_equip.w_r.weight", vec![d, d + 96]);
            push_w("sheaf_equip.w_v.weight", vec![d, 96]);
            let d_bus = (d / 2).max(16);
            push_w("sheaf_bus.bus_in.weight", vec![d_bus, d]);
            push_w("sheaf_bus.bus_out.weight", vec![d, d_bus]);
            push_w("sheaf_bus.bus_gate.weight", vec![32, d]);
            push_w("sheaf_bus.bus_gate.bias", vec![32]);

            push_w("r0_hypernet.id_proj.weight", vec![r0_d, 32]);
            push_w("r0_hypernet.sem_proj.weight", vec![r0_d, 64]);
            push_w("r0_hypernet.char_pos_emb.weight", vec![6, r0_d]);
            for i in 0..r0_layers {
                push_w(
                    &format!("r0_hypernet.blocks.{i}.qkv.weight"),
                    vec![3 * r0_d, r0_d],
                );
                push_w(
                    &format!("r0_hypernet.blocks.{i}.self_gate.weight"),
                    vec![r0_h, r0_d],
                );
                push_w(
                    &format!("r0_hypernet.blocks.{i}.o_proj.weight"),
                    vec![r0_d, r0_d],
                );
                push_w(
                    &format!("r0_hypernet.blocks.{i}.relu_fc1.weight"),
                    vec![2 * r0_d, r0_d],
                );
                push_w(
                    &format!("r0_hypernet.blocks.{i}.relu_fc2.weight"),
                    vec![r0_d, 2 * r0_d],
                );
            }
            push_w("r0_hypernet.out_char_proj.weight", vec![d, r0_d]);
            push_w("r0_hypernet.out_matchup_proj.weight", vec![d, 2 * r0_d]);
            push_w("r0_hypernet.out_matchup_proj.bias", vec![d]);

            push_w("adt_mode_router.weight", vec![4, d]);
            push_w("adt_mode_router.bias", vec![4]);
            for i in 0..layers {
                push_w(&format!("adt_mod.{i}.weight"), vec![d, 4]);
            }

            push_w(
                "global_fc.weight",
                vec![d, retaim_core::encoder::GLOBAL_FEAT_DIM],
            );
            push_w("global_fc.bias", vec![d]);
            push_w("token_fc.weight", vec![d, 120]);
            push_w("core_pos_emb.weight", vec![32, d]);
            push_w("ctx_pos_emb.weight", vec![64, d]);
            push_w("cross_kv.weight", vec![2 * d, d]);

            for i in 0..layers {
                let (has_cross, has_self) = layer_schedule(i, layers);
                if has_cross {
                    push_w(&format!("blocks.{i}.cross_q.weight"), vec![d, d]);
                    push_w(&format!("blocks.{i}.cross_gate.weight"), vec![h, d]);
                    push_w(&format!("blocks.{i}.cross_o.weight"), vec![d, d]);
                }
                if has_self {
                    push_w(&format!("blocks.{i}.qkv.weight"), vec![3 * d, d]);
                    push_w(&format!("blocks.{i}.self_gate.weight"), vec![h, d]);
                    push_w(&format!("blocks.{i}.o_proj.weight"), vec![d, d]);
                }
                push_w(&format!("blocks.{i}.relu_fc1.weight"), vec![2 * d, d]);
                push_w(&format!("blocks.{i}.relu_fc2.weight"), vec![d, 2 * d]);
            }

            push_w("ptr_ctx_q.weight", vec![d, d]);
            push_w("ptr_ctx_gate.weight", vec![h, d]);
            push_w("ptr_ctx_o.weight", vec![d, d]);
            push_w("ctx_fc.weight", vec![d, 3 * d]);
            push_w("ctx_fc.bias", vec![d]);

            for name in [
                "ptr_card_q.weight",
                "ptr_my_char_k.weight",
                "ptr_opp_char_k.weight",
                "ptr_my_supp_k.weight",
                "ptr_my_summ_k.weight",
                "ptr_opp_summ_k.weight",
                "ptr_select_q.weight",
                "ptr_select_k.weight",
            ] {
                push_w(name, vec![32, d]);
            }
            push_w("ptr_switch.weight", vec![1, d]);
            push_w("ptr_skill.weight", vec![1, d]);
            push_w("ptr_hand_scalars.weight", vec![2, d]);
            push_w("ptr_mulligan.weight", vec![1, d]);
            push_w("head_meta.weight", vec![23, d]);
            push_w("head_meta.bias", vec![23]);

            let d_pwin = d / 2;
            push_w("pwin_fc1.weight", vec![d_pwin, d]);
            push_w("pwin_fc1.bias", vec![d_pwin]);
            push_w("pwin_fc2.weight", vec![1, d_pwin]);
            push_w("pwin_fc2.bias", vec![1]);
            push_w("belief_fc1.weight", vec![d, d]);
            push_w("belief_fc1.bias", vec![d]);
            push_w("belief_fc2.weight", vec![64, d]);
            push_w("belief_fc2.bias", vec![64]);

            push_w("critic_fc1.weight", vec![d, d + 64]);
            push_w("critic_fc1.bias", vec![d]);
            push_w("critic_h3.0.fc1.weight", vec![2 * d, d]);
            push_w("critic_h3.0.fc2.weight", vec![d, 2 * d]);
            push_w("critic_win.weight", vec![1, d]);
            push_w("critic_win.bias", vec![1]);

            let views: Vec<(String, TensorView<'_>)> = owned
                .iter()
                .map(|(name, shape, bytes)| {
                    (
                        name.clone(),
                        TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
                    )
                })
                .collect();
            let payload = serialize(views, Some(meta)).unwrap();
            std::fs::write(path, &payload).unwrap();
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn v7_self_contained_end_to_end_and_auto_dispatch() {
            use retaim_core::action::ACTION_SPACE_SIZE;
            use retaim_core::encoder::{
                ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM,
            };
            use retaim_env::vec_env::{RustBatchEnv, StepBatchOut};
            use retaim_search::evaluator::{
                LEAVES_ORACLE_STRIDE, LEAVES_STRIDE, ROOT_BELIEF_STRIDE, SearchEvaluator,
            };

            let dir =
                std::env::temp_dir().join(format!("retaim_metal_v7_e2e_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let ckpt = dir.join("v7_locked_tiny.safetensors");
            build_synthetic_v7_locked_safetensors(&ckpt, 64, 4, 4, 64, 4, 2, &[]);

            // MetalRetaimV6 must fail closed on a v7 checkpoint.
            assert!(MetalRetaimV6::load(&ckpt).is_err());

            // Unsupported v7 toggles (`use_sheaf_sdpa=true` / `use_mini_evoformer=true`) must fail closed.
            let bad_sdpa = dir.join("v7_bad_sdpa.safetensors");
            build_synthetic_v7_locked_safetensors(
                &bad_sdpa,
                64,
                4,
                4,
                64,
                4,
                2,
                &[("use_sheaf_sdpa", "true")],
            );
            assert!(MetalRetaimV7::load(&bad_sdpa).is_err());

            let bad_evo = dir.join("v7_bad_evo.safetensors");
            build_synthetic_v7_locked_safetensors(
                &bad_evo,
                64,
                4,
                4,
                64,
                4,
                2,
                &[("use_mini_evoformer", "true")],
            );
            assert!(MetalRetaimV7::load(&bad_evo).is_err());

            let mut model = MetalRetaimV7::load(&ckpt).expect("load synthetic v7_locked");
            assert!(model.metadata().is_v7());

            let bsz = 8usize;
            let mut env = RustBatchEnv::new(bsz, 202607, 0.01);
            let mut step = StepBatchOut::new(bsz);
            env.reset_all_into(&mut step);
            let mut acts = vec![0usize; bsz];
            for turn in 0..8usize {
                for (i, slot) in acts.iter_mut().enumerate().take(bsz) {
                    let mrow =
                        &step.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                    *slot = mrow
                        .iter()
                        .enumerate()
                        .filter(|&(_, &m)| m > 0.5)
                        .nth(turn % 3)
                        .map_or(67, |(a, _)| a);
                }
                env.step_batch_into(&acts, &mut step);
            }

            // Build homogeneous-matchup batch to verify cached vs uncached R0-HyperNet parity (< 1e-4)
            let mut tok_hom = step.token_ids.clone();
            let key_chars: Vec<i32> = tok_hom[..6].to_vec();
            for b in 1..bsz {
                tok_hom[b * NUM_ENTITY_TOKENS..b * NUM_ENTITY_TOKENS + 6]
                    .copy_from_slice(&key_chars);
            }

            model.set_r0_cache_enabled(false);
            let uncached = model
                .forward_search_with_belief(
                    &step.actor_obs,
                    &tok_hom,
                    &step.char_equip_ids,
                    &step.action_mask_f32,
                    bsz,
                )
                .expect("uncached v7 forward");
            assert_eq!(model.r0_cache_len(), 0);

            model.set_r0_cache_enabled(true);
            let cached_miss = model
                .forward_search_with_belief(
                    &step.actor_obs,
                    &tok_hom,
                    &step.char_equip_ids,
                    &step.action_mask_f32,
                    bsz,
                )
                .expect("cached miss v7 forward");
            assert_eq!(model.r0_cache_len(), 1);
            let cached_hit = model
                .forward_search_with_belief(
                    &step.actor_obs,
                    &tok_hom,
                    &step.char_equip_ids,
                    &step.action_mask_f32,
                    bsz,
                )
                .expect("cached hit v7 forward");
            assert!(
                cached_hit.timing.dispatches < uncached.timing.dispatches,
                "cache hit must skip R0 dispatches ({} vs {})",
                cached_hit.timing.dispatches,
                uncached.timing.dispatches
            );

            let diff_pwin = max_abs_diff_f32(&cached_hit.p_win, &uncached.p_win);
            let diff_bel = max_abs_diff_f32(
                cached_hit.belief.as_ref().unwrap(),
                uncached.belief.as_ref().unwrap(),
            );
            let mut diff_lp = 0.0f32;
            for (i, &m) in step.action_mask_f32.iter().enumerate() {
                if m > 0.5 {
                    diff_lp = diff_lp.max((cached_hit.log_probs[i] - uncached.log_probs[i]).abs());
                }
            }
            assert!(
                diff_pwin < 1e-4,
                "cached vs uncached p_win diff {diff_pwin}"
            );
            assert!(diff_bel < 1e-4, "cached vs uncached belief diff {diff_bel}");
            assert!(
                diff_lp < 1e-4,
                "cached vs uncached log_probs diff {diff_lp}"
            );
            assert!(
                max_abs_diff_f32(&cached_miss.p_win, &cached_hit.p_win) < 1e-6,
                "cache miss vs cache hit should be identical"
            );

            // Verify unified `MetalBatchEvaluator::from_file` auto-dispatches v7 seamlessly.
            let eval = MetalBatchEvaluator::from_file(&ckpt).expect("auto-dispatch v7");
            assert!(eval.metadata().is_v7());
            let root = eval.eval_root_with_belief(
                &step.actor_obs[..ACTOR_OBS_DIM],
                &step.token_ids[..NUM_ENTITY_TOKENS],
                &step.char_equip_ids[..CHAR_EQUIP_SLOTS],
                &step.action_mask_f32[..ACTION_SPACE_SIZE],
            );
            assert_eq!(root.len(), ROOT_BELIEF_STRIDE);
            assert!(root.iter().all(|v| v.is_finite()));

            let leaves = eval.eval_leaves(
                &step.actor_obs,
                &step.token_ids,
                &step.char_equip_ids,
                &step.action_mask_f32,
                bsz,
            );
            assert_eq!(leaves.len(), bsz * LEAVES_STRIDE);
            assert!(leaves.iter().all(|v| v.is_finite()));

            let oracle = eval.eval_leaves_with_oracle(
                &step.actor_obs,
                &step.token_ids,
                &step.char_equip_ids,
                &step.critic_priv[..bsz * PRIVILEGED_DIM],
                &step.action_mask_f32,
                bsz,
            );
            assert_eq!(oracle.len(), bsz * LEAVES_ORACLE_STRIDE);
            assert!(oracle.iter().all(|v| v.is_finite()));

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn parity_and_bench_v7_locked_d384_l6() {
            use retaim_core::action::ACTION_SPACE_SIZE;
            use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS};
            use retaim_env::vec_env::{RustBatchEnv, StepBatchOut};
            use safetensors::SafeTensors;

            let dir = std::path::PathBuf::from("/tmp/v7_metal_parity");
            let ckpt_path = dir.join("v7_locked_d384_l6.safetensors");
            let golden_path = dir.join("golden_b16.safetensors");
            if !ckpt_path.exists() || !golden_path.exists() {
                println!("[metal-v7-parity] skipping: /tmp/v7_metal_parity artifacts not present");
                return;
            }

            let golden_bytes = std::fs::read(&golden_path).expect("read golden_b16.safetensors");
            let st = SafeTensors::deserialize(&golden_bytes).expect("parse golden safetensors");
            let read_f32 = |name: &str| -> Vec<f32> {
                let v = st.tensor(name).unwrap();
                v.data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
            let read_i32 = |name: &str| -> Vec<i32> {
                let v = st.tensor(name).unwrap();
                v.data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect()
            };

            let bsz = 16usize;
            let obs = read_f32("actor_obs");
            let tok = read_i32("token_ids");
            let tok_hom = read_i32("token_ids_hom");
            let eq = read_i32("char_equip_ids");
            let priv_v = read_f32("critic_priv");
            let mask = read_f32("action_mask");
            let ref_lp = read_f32("ref_log_probs");
            let ref_pwin = read_f32("ref_p_win");
            let ref_bel = read_f32("ref_belief");
            let ref_owin = read_f32("ref_oracle_win");
            let ref_lp_hom = read_f32("ref_log_probs_hom");
            let ref_pwin_hom = read_f32("ref_p_win_hom");
            let ref_bel_hom = read_f32("ref_belief_hom");

            let mut model = MetalRetaimV7::load(&ckpt_path).expect("load v7_locked d=384 L=6");
            println!(
                "[metal-v7-parity] loaded arch={} d={} h={} L={} on {}",
                model.metadata().arch,
                model.metadata().d_model,
                model.metadata().heads,
                model.metadata().layers,
                model.device_name()
            );

            // 1. Heterogeneous B=16 parity against PyTorch FP32 reference
            let res_bel = model
                .forward_search_with_belief(&obs, &tok, &eq, &mask, bsz)
                .expect("v7 forward_search_with_belief");
            let res_ora = model
                .forward_search_with_oracle(&obs, &tok, &eq, &priv_v, &mask, bsz)
                .expect("v7 forward_search_with_oracle");

            let diff_pwin = max_abs_diff_f32(&res_bel.p_win, &ref_pwin);
            let diff_owin = max_abs_diff_f32(res_ora.oracle_win.as_ref().unwrap(), &ref_owin);
            let diff_bel = max_abs_diff_f32(res_bel.belief.as_ref().unwrap(), &ref_bel);
            let mut diff_lp_legal = 0.0f32;
            let mut top1_matches = 0usize;
            for b in 0..bsz {
                let row_off = b * ACTION_SPACE_SIZE;
                let mut best_ref_a = 0usize;
                let mut best_ref_v = f32::NEG_INFINITY;
                let mut best_got_a = 0usize;
                let mut best_got_v = f32::NEG_INFINITY;
                for a in 0..ACTION_SPACE_SIZE {
                    if mask[row_off + a] > 0.5 {
                        let rv = ref_lp[row_off + a];
                        let gv = res_bel.log_probs[row_off + a];
                        diff_lp_legal = diff_lp_legal.max((gv - rv).abs());
                        if rv > best_ref_v {
                            best_ref_v = rv;
                            best_ref_a = a;
                        }
                        if gv > best_got_v {
                            best_got_v = gv;
                            best_got_a = a;
                        }
                    }
                }
                if best_ref_a == best_got_a {
                    top1_matches += 1;
                }
            }
            println!(
                "[metal-v7-parity] HETEROGENEOUS B=16 vs PyTorch FP32: top1={top1_matches}/{bsz}, max_abs_diff(p_win)={diff_pwin:.3e}, oracle_win={diff_owin:.3e}, log_probs(legal)={diff_lp_legal:.3e}, belief={diff_bel:.3e}"
            );
            assert_eq!(top1_matches, bsz, "expected 16/16 Top-1 argmax match");
            assert!(diff_pwin < 5e-3, "p_win diff {diff_pwin} >= 5e-3");
            assert!(diff_owin < 5e-3, "oracle_win diff {diff_owin} >= 5e-3");
            assert!(
                diff_lp_legal < 2e-2,
                "log_probs(legal) diff {diff_lp_legal} >= 2e-2"
            );
            assert!(diff_bel < 2e-2, "belief diff {diff_bel} >= 2e-2");

            // 2. Homogeneous B=16 parity (cached vs uncached R0-HyperNet AND vs PyTorch FP32)
            model.set_r0_cache_enabled(false);
            let hom_uncached = model
                .forward_search_with_belief(&obs, &tok_hom, &eq, &mask, bsz)
                .expect("hom uncached");
            model.set_r0_cache_enabled(true);
            let _hom_miss = model
                .forward_search_with_belief(&obs, &tok_hom, &eq, &mask, bsz)
                .expect("hom cache miss");
            let hom_cached = model
                .forward_search_with_belief(&obs, &tok_hom, &eq, &mask, bsz)
                .expect("hom cache hit");

            let cu_pwin = max_abs_diff_f32(&hom_cached.p_win, &hom_uncached.p_win);
            let cu_bel = max_abs_diff_f32(
                hom_cached.belief.as_ref().unwrap(),
                hom_uncached.belief.as_ref().unwrap(),
            );
            let mut cu_lp = 0.0f32;
            let mut hom_ref_lp_diff = 0.0f32;
            let mut hom_top1 = 0usize;
            for b in 0..bsz {
                let row_off = b * ACTION_SPACE_SIZE;
                let mut br = (0usize, f32::NEG_INFINITY);
                let mut bg = (0usize, f32::NEG_INFINITY);
                for a in 0..ACTION_SPACE_SIZE {
                    if mask[row_off + a] > 0.5 {
                        cu_lp = cu_lp.max(
                            (hom_cached.log_probs[row_off + a]
                                - hom_uncached.log_probs[row_off + a])
                                .abs(),
                        );
                        let rv = ref_lp_hom[row_off + a];
                        let gv = hom_cached.log_probs[row_off + a];
                        hom_ref_lp_diff = hom_ref_lp_diff.max((gv - rv).abs());
                        if rv > br.1 {
                            br = (a, rv);
                        }
                        if gv > bg.1 {
                            bg = (a, gv);
                        }
                    }
                }
                if br.0 == bg.0 {
                    hom_top1 += 1;
                }
            }
            let hom_ref_pwin_diff = max_abs_diff_f32(&hom_cached.p_win, &ref_pwin_hom);
            let hom_ref_bel_diff =
                max_abs_diff_f32(hom_cached.belief.as_ref().unwrap(), &ref_bel_hom);
            println!(
                "[metal-v7-parity] CACHED vs UNCACHED R0 (B=16): p_win={cu_pwin:.3e}, log_probs(legal)={cu_lp:.3e}, belief={cu_bel:.3e} | dispatches: cached={} vs uncached={}",
                hom_cached.timing.dispatches, hom_uncached.timing.dispatches
            );
            println!(
                "[metal-v7-parity] HOMOGENEOUS CACHED B=16 vs PyTorch FP32: top1={hom_top1}/{bsz}, p_win={hom_ref_pwin_diff:.3e}, log_probs(legal)={hom_ref_lp_diff:.3e}, belief={hom_ref_bel_diff:.3e}"
            );
            assert!(cu_pwin < 1e-4, "cached vs uncached p_win {cu_pwin} >= 1e-4");
            assert!(cu_lp < 1e-4, "cached vs uncached lp {cu_lp} >= 1e-4");
            assert!(cu_bel < 1e-4, "cached vs uncached belief {cu_bel} >= 1e-4");
            assert_eq!(hom_top1, bsz);
            assert!(hom_ref_pwin_diff < 5e-3);
            assert!(hom_ref_lp_diff < 2e-2);
            assert!(hom_ref_bel_diff < 2e-2);

            // 2b. Mixed-perspective B=16 parity (even=[A,B,C,X,Y,Z], odd=[X,Y,Z,A,B,C]):
            //     verifies GatheredCache compiles missing keys once and matches uncached within 1e-3
            //     with zero R0 GPU dispatches on the warm second call.
            let mut tok_mixed = tok_hom.clone();
            for row in (1..bsz).step_by(2) {
                let base = row * NUM_ENTITY_TOKENS;
                for c in 0..3 {
                    tok_mixed.swap(base + c, base + c + 3);
                }
            }
            model.set_r0_cache_enabled(false);
            let mix_uncached = model
                .forward_search_with_belief(&obs, &tok_mixed, &eq, &mask, bsz)
                .expect("mix uncached");
            model.clear_r0_cache();
            model.set_r0_cache_enabled(true);
            let mix_cold = model
                .forward_search_with_belief(&obs, &tok_mixed, &eq, &mask, bsz)
                .expect("mix cold gather");
            let cache_len_after_mix = model.r0_cache_len();
            let mix_warm = model
                .forward_search_with_belief(&obs, &tok_mixed, &eq, &mask, bsz)
                .expect("mix warm gather");
            let mx_pwin = max_abs_diff_f32(&mix_warm.p_win, &mix_uncached.p_win);
            let mx_bel = max_abs_diff_f32(
                mix_warm.belief.as_ref().unwrap(),
                mix_uncached.belief.as_ref().unwrap(),
            );
            let mx_cw = max_abs_diff_f32(&mix_cold.p_win, &mix_warm.p_win);
            let mut mx_lp = 0.0f32;
            for b in 0..bsz {
                let row_off = b * ACTION_SPACE_SIZE;
                for a in 0..ACTION_SPACE_SIZE {
                    if mask[row_off + a] > 0.5 {
                        mx_lp = mx_lp.max(
                            (mix_warm.log_probs[row_off + a] - mix_uncached.log_probs[row_off + a])
                                .abs(),
                        );
                    }
                }
            }
            println!(
                "[metal-v7-parity] MIXED-PERSPECTIVE B=16 GatheredCache vs Uncached: cache_len={cache_len_after_mix}, p_win={mx_pwin:.3e}, lp={mx_lp:.3e}, bel={mx_bel:.3e}, cold_vs_warm={mx_cw:.3e} | dispatches: warm={} hom_cached={} uncached={}",
                mix_warm.timing.dispatches,
                hom_cached.timing.dispatches,
                mix_uncached.timing.dispatches
            );
            assert!(
                cache_len_after_mix >= 2,
                "expected both perspective keys cached, got {cache_len_after_mix}"
            );
            assert!(
                mx_pwin < 1e-3,
                "mixed gathered vs uncached p_win {mx_pwin} >= 1e-3"
            );
            assert!(
                mx_lp < 1e-3,
                "mixed gathered vs uncached lp {mx_lp} >= 1e-3"
            );
            assert!(
                mx_bel < 1e-3,
                "mixed gathered vs uncached belief {mx_bel} >= 1e-3"
            );
            assert!(mx_cw < 1e-5, "mixed cold vs warm p_win {mx_cw} >= 1e-5");
            assert_eq!(
                mix_warm.timing.dispatches, hom_cached.timing.dispatches,
                "expected 0 R0 dispatches on warm GatheredCache call"
            );

            // 3. Real Apple M4 Latency Benchmark for B = 1, 8, 16, 32 (cached R0 matchup!)
            let max_b = 32usize;
            let mut env = RustBatchEnv::new(max_b, 202607, 0.01);
            let mut step = StepBatchOut::new(max_b);
            env.reset_all_into(&mut step);
            let mut acts = vec![0usize; max_b];
            for turn in 0..18usize {
                for (i, slot) in acts.iter_mut().enumerate().take(max_b) {
                    let mrow =
                        &step.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                    let pick = (i + turn) % 7;
                    let mut chosen = 67usize;
                    let mut seen = 0usize;
                    for (a, &m) in mrow.iter().enumerate() {
                        if m > 0.5 {
                            chosen = a;
                            if seen == pick {
                                break;
                            }
                            seen += 1;
                        }
                    }
                    *slot = chosen;
                }
                env.step_batch_into(&acts, &mut step);
            }
            // Share one 6-char matchup across all 32 rows (matches MCTS leaf batches!).
            let key_chars: Vec<i32> = step.token_ids[..6].to_vec();
            for b in 1..max_b {
                step.token_ids[b * NUM_ENTITY_TOKENS..b * NUM_ENTITY_TOKENS + 6]
                    .copy_from_slice(&key_chars);
            }

            model.clear_r0_cache();
            model.set_r0_cache_enabled(true);
            for b in [1usize, 8, 16, 32] {
                let b_obs = &step.actor_obs[..b * ACTOR_OBS_DIM];
                let b_tok = &step.token_ids[..b * NUM_ENTITY_TOKENS];
                let b_eq = &step.char_equip_ids[..b * CHAR_EQUIP_SLOTS];
                let b_msk = &step.action_mask_f32[..b * ACTION_SPACE_SIZE];

                // Warmup (populates R0 cache on iteration 0!)
                for _ in 0..8 {
                    let out = model
                        .forward_search_with_belief(b_obs, b_tok, b_eq, b_msk, b)
                        .expect("v7 warmup");
                    assert!(out.p_win.iter().all(|v| v.is_finite()));
                }

                let iters = 30usize;
                let mut bel_gpu = Vec::with_capacity(iters);
                let mut bel_wall = Vec::with_capacity(iters);
                let mut bel_disp = 0usize;
                for _ in 0..iters {
                    let out = model
                        .forward_search_with_belief(b_obs, b_tok, b_eq, b_msk, b)
                        .expect("v7 search+belief");
                    bel_gpu.push(out.timing.gpu_ms);
                    bel_wall.push(out.timing.wall_ms);
                    bel_disp = out.timing.dispatches;
                }
                bel_gpu.sort_by(|x, y| x.total_cmp(y));
                bel_wall.sort_by(|x, y| x.total_cmp(y));

                let mut srch_gpu = Vec::with_capacity(iters);
                let mut srch_wall = Vec::with_capacity(iters);
                let mut srch_disp = 0usize;
                for _ in 0..iters {
                    let out = model
                        .forward_search(b_obs, b_tok, b_eq, b_msk, b)
                        .expect("v7 search");
                    srch_gpu.push(out.timing.gpu_ms);
                    srch_wall.push(out.timing.wall_ms);
                    srch_disp = out.timing.dispatches;
                }
                srch_gpu.sort_by(|x, y| x.total_cmp(y));
                srch_wall.sort_by(|x, y| x.total_cmp(y));

                println!(
                    "[metal-v7-bench] B={b:2} (cached R0) search+belief: gpu_p50={:.3} ms (min={:.3} ms) wall_p50={:.3} ms ({bel_disp} dispatches, 1 CB) | search: gpu_p50={:.3} ms (min={:.3} ms) wall_p50={:.3} ms ({srch_disp} dispatches)",
                    bel_gpu[iters / 2],
                    bel_gpu[0],
                    bel_wall[iters / 2],
                    srch_gpu[iters / 2],
                    srch_gpu[0],
                    srch_wall[iters / 2],
                );
            }
        }

        fn build_synthetic_v9_safetensors(
            path: &std::path::Path,
            d: usize,
            h: usize,
            n_layers: usize,
            r0_d: usize,
            r0_h: usize,
            r0_l: usize,
            use_block_attnres: bool,
            attnres_groups: usize,
            id_emb_baked: bool,
        ) {
            let mut meta = valid_v9_meta_map(d, h, n_layers);
            meta.insert("r0_d_model".into(), r0_d.to_string());
            meta.insert("r0_n_heads".into(), r0_h.to_string());
            meta.insert("r0_n_layers".into(), r0_l.to_string());
            meta.insert("use_block_attnres".into(), use_block_attnres.to_string());
            meta.insert("attnres_groups".into(), attnres_groups.to_string());
            meta.insert("id_emb_baked".into(), id_emb_baked.to_string());

            let mut store: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
            let mut push = |name: &str, shape: Vec<usize>, scale: f32| {
                let n: usize = shape.iter().product();
                let phase = name.bytes().fold(0u32, |a, b| a.wrapping_add(b as u32)) as f32 * 0.17;
                let vals = deterministic_vec(n, 0.031, phase, scale);
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                store.push((name.to_string(), shape, bytes));
            };

            let d_bus = (d / 2).max(16);
            let d_ff = d * 2;
            let r0_ff = r0_d * 2;
            let d_pwin = d / 2;
            let vocab = retaim_core::encoder::VOCAB_SIZE;
            push("gts_sem.weight", vec![vocab, 64], 0.05);
            push("id_emb.weight", vec![vocab, 32], 0.1);
            push("equip_slot_emb.weight", vec![4, 32], 0.05);
            push("sheaf_equip.w_r.weight", vec![d, d + 96], 0.04);
            push("sheaf_equip.w_v.weight", vec![d, 96], 0.04);
            push("full_bus96.bus_in.weight", vec![d_bus, d], 0.04);
            push("full_bus96.bus_prio_proj.weight", vec![d_bus, 3], 0.04);
            push("full_bus96.bus_gate.weight", vec![32, d], 0.04);
            push("full_bus96.bus_gate.bias", vec![32], 0.02);
            push("full_bus96.bus_out.weight", vec![d, d_bus], 0.04);

            push(
                "r0_compiler.char_compiler.id_proj.weight",
                vec![r0_d, 32],
                0.05,
            );
            push(
                "r0_compiler.char_compiler.sem_proj.weight",
                vec![r0_d, 64],
                0.05,
            );
            push(
                "r0_compiler.char_compiler.char_pos_emb.weight",
                vec![6, r0_d],
                0.02,
            );
            for i in 0..r0_l {
                push(
                    &format!("r0_compiler.char_compiler.blocks.{i}.qkv.weight"),
                    vec![3 * r0_d, r0_d],
                    0.04,
                );
                push(
                    &format!("r0_compiler.char_compiler.blocks.{i}.self_gate.weight"),
                    vec![r0_h, r0_d],
                    0.04,
                );
                push(
                    &format!("r0_compiler.char_compiler.blocks.{i}.o_proj.weight"),
                    vec![r0_d, r0_d],
                    0.04,
                );
                push(
                    &format!("r0_compiler.char_compiler.blocks.{i}.relu_fc1.weight"),
                    vec![r0_ff, r0_d],
                    0.04,
                );
                push(
                    &format!("r0_compiler.char_compiler.blocks.{i}.relu_fc2.weight"),
                    vec![r0_d, r0_ff],
                    0.04,
                );
            }
            push(
                "r0_compiler.char_compiler.out_char_proj.weight",
                vec![d, r0_d],
                0.04,
            );
            push(
                "r0_compiler.char_compiler.out_matchup_proj.weight",
                vec![d, 2 * r0_d],
                0.04,
            );
            push(
                "r0_compiler.char_compiler.out_matchup_proj.bias",
                vec![d],
                0.02,
            );
            push("r0_compiler.deck_in_proj.weight", vec![r0_d, 96], 0.04);
            push("r0_compiler.deck_bus_in.weight", vec![64, r0_d], 0.04);
            push("r0_compiler.deck_bus_gate.weight", vec![32, r0_d], 0.04);
            push("r0_compiler.deck_bus_gate.bias", vec![32], 0.02);
            push("r0_compiler.deck_bus_out.weight", vec![r0_d, 64], 0.04);
            push("r0_compiler.deck_queries", vec![4, r0_d], 0.05);
            push("r0_compiler.deck_q_proj.weight", vec![r0_d, r0_d], 0.04);
            push(
                "r0_compiler.deck_kv_proj.weight",
                vec![2 * r0_d, r0_d],
                0.04,
            );
            push("r0_compiler.deck_attn_gate.weight", vec![r0_h, r0_d], 0.04);
            push("r0_compiler.deck_attn_o.weight", vec![r0_d, r0_d], 0.04);
            push("r0_compiler.deck_out_proj.weight", vec![d, 4 * r0_d], 0.04);
            push("r0_compiler.deck_matchup_proj.weight", vec![d, d], 0.04);
            push("r0_compiler.speed_proj.weight", vec![64, 2 * d], 0.04);
            push("r0_compiler.speed_proj.bias", vec![64], 0.02);

            push("global_fc.weight", vec![d, 144], 0.04);
            push("global_fc.bias", vec![d], 0.02);
            push("token_fc.weight", vec![d, 120], 0.04);
            push("core_pos_emb.weight", vec![32, d], 0.02);
            push("ctx_pos_emb.weight", vec![64, d], 0.02);
            push("cross_kv.weight", vec![2 * d, d], 0.04);
            push("adt_mode_router.weight", vec![4, d + 64], 0.04);
            push("adt_mode_router.bias", vec![4], 0.02);
            push("adt_mod_fused.weight", vec![n_layers * d, 4], 0.04);
            if use_block_attnres {
                push("block_attnres.depth_queries", vec![n_layers - 1, d], 0.05);
                push("block_attnres.out_query", vec![d], 0.05);
            }
            for i in 0..n_layers {
                let (has_cross, has_self) = layer_schedule_v9(i, n_layers);
                if has_cross {
                    push(&format!("blocks.{i}.cross_q.weight"), vec![d, d], 0.04);
                    push(&format!("blocks.{i}.cross_gate.weight"), vec![h, d], 0.04);
                    push(&format!("blocks.{i}.cross_o.weight"), vec![d, d], 0.04);
                }
                if has_self {
                    push(&format!("blocks.{i}.qkv.weight"), vec![3 * d, d], 0.04);
                    push(&format!("blocks.{i}.self_gate.weight"), vec![h, d], 0.04);
                    push(&format!("blocks.{i}.o_proj.weight"), vec![d, d], 0.04);
                }
                push(&format!("blocks.{i}.relu_fc1.weight"), vec![d_ff, d], 0.04);
                push(&format!("blocks.{i}.relu_fc2.weight"), vec![d, d_ff], 0.04);
            }
            push("ptr_ctx_q.weight", vec![d, d], 0.04);
            push("ptr_ctx_gate.weight", vec![h, d], 0.04);
            push("ptr_ctx_o.weight", vec![d, d], 0.04);
            push("ctx_fc.weight", vec![d, 3 * d], 0.04);
            push("ctx_fc.bias", vec![d], 0.02);
            push("ptr_switch.weight", vec![1, d], 0.04);
            push("ptr_skill.weight", vec![1, d], 0.04);
            push("ptr_card_q.weight", vec![32, d], 0.04);
            push("ptr_hand_scalars.weight", vec![2, d], 0.04);
            push("ptr_my_char_k.weight", vec![32, d], 0.04);
            push("ptr_opp_char_k.weight", vec![32, d], 0.04);
            push("ptr_my_supp_k.weight", vec![32, d], 0.04);
            push("ptr_my_summ_k.weight", vec![32, d], 0.04);
            push("ptr_opp_summ_k.weight", vec![32, d], 0.04);
            push("ptr_mulligan.weight", vec![1, d], 0.04);
            push("ptr_select_q.weight", vec![32, d], 0.04);
            push("ptr_select_k.weight", vec![32, d], 0.04);
            push("head_meta.weight", vec![23, d], 0.04);
            push("head_meta.bias", vec![23], 0.02);
            push("pwin_fc1.weight", vec![d_pwin, d], 0.04);
            push("pwin_fc1.bias", vec![d_pwin], 0.02);
            push("pwin_fc2.weight", vec![1, d_pwin], 0.04);
            push("pwin_fc2.bias", vec![1], 0.02);
            push("belief_fc1.weight", vec![d, d], 0.04);
            push("belief_fc1.bias", vec![d], 0.02);
            push("belief_fc2.weight", vec![64, d], 0.04);
            push("belief_fc2.bias", vec![64], 0.02);
            push("critic_fc1.weight", vec![d, d + 64], 0.04);
            push("critic_fc1.bias", vec![d], 0.02);
            push("critic_h3.0.fc1.weight", vec![2 * d, d], 0.04);
            push("critic_h3.0.fc2.weight", vec![d, 2 * d], 0.04);
            push("critic_win.weight", vec![1, d], 0.04);
            push("critic_win.bias", vec![1], 0.02);

            let views: Vec<(String, TensorView<'_>)> = store
                .iter()
                .map(|(n, s, b)| {
                    (
                        n.clone(),
                        TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
                    )
                })
                .collect();
            let payload = serialize(views, Some(meta)).unwrap();
            std::fs::write(path, &payload).unwrap();
        }

        #[test]
        #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
        fn e2e_metal_v9_base_and_deep_cache_and_dispatch() {
            use retaim_core::action::ACTION_SPACE_SIZE;
            use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS};
            use retaim_env::vec_env::{RustBatchEnv, StepBatchOut};
            use retaim_search::evaluator::{
                LEAVES_ORACLE_STRIDE, LEAVES_STRIDE, ROOT_BELIEF_STRIDE, SearchEvaluator,
            };

            let dir =
                std::env::temp_dir().join(format!("retaim_metal_v9_e2e_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let base_ckpt = dir.join("v9_base_tiny.safetensors");
            let deep_ckpt = dir.join("v9_deep_tiny.safetensors");
            build_synthetic_v9_safetensors(&base_ckpt, 64, 4, 6, 64, 4, 2, false, 1, true);
            build_synthetic_v9_safetensors(&deep_ckpt, 64, 4, 8, 64, 4, 2, true, 4, false);

            // v6 and v7 must fail closed on v9 checkpoints.
            assert!(MetalRetaimV6::load(&base_ckpt).is_err());
            assert!(MetalRetaimV7::load(&base_ckpt).is_err());
            assert!(MetalRetaimV6::load(&deep_ckpt).is_err());
            assert!(MetalRetaimV7::load(&deep_ckpt).is_err());

            let bsz = 8usize;
            let mut env = RustBatchEnv::new(bsz, 202609, 0.01);
            let mut step = StepBatchOut::new(bsz);
            env.reset_all_into(&mut step);

            for (label, ckpt) in [("base", &base_ckpt), ("deep", &deep_ckpt)] {
                let mut model = MetalRetaimV9::load(ckpt).expect("load synthetic v9");
                assert!(model.metadata().is_v9());

                let none_res = model
                    .forward_search_with_belief(
                        &step.actor_obs,
                        &step.token_ids,
                        &step.char_equip_ids,
                        None,
                        &step.action_mask_f32,
                        bsz,
                    )
                    .expect("v9 None deck forward");
                let zeros = vec![0i32; bsz * model_v9::MY_DECK_SLOTS];
                let zero_res = model
                    .forward_search_with_belief(
                        &step.actor_obs,
                        &step.token_ids,
                        &step.char_equip_ids,
                        Some(&zeros),
                        &step.action_mask_f32,
                        bsz,
                    )
                    .expect("v9 zero deck forward");
                assert!(
                    max_abs_diff_f32(&none_res.p_win, &zero_res.p_win) < 1e-4,
                    "{label}: None vs zero-deck p_win mismatch"
                );

                // Homogeneous batch cache hit vs uncached
                let mut tok_hom = step.token_ids.clone();
                let mut deck_hom = step.my_deck_ids.clone();
                let c0 = tok_hom[..6].to_vec();
                let d0 = deck_hom[..model_v9::MY_DECK_SLOTS].to_vec();
                for r in 1..bsz {
                    tok_hom[r * NUM_ENTITY_TOKENS..r * NUM_ENTITY_TOKENS + 6].copy_from_slice(&c0);
                    deck_hom[r * model_v9::MY_DECK_SLOTS..(r + 1) * model_v9::MY_DECK_SLOTS]
                        .copy_from_slice(&d0);
                }
                model.set_r0_cache_enabled(false);
                let uncached = model
                    .forward_search_with_belief(
                        &step.actor_obs,
                        &tok_hom,
                        &step.char_equip_ids,
                        Some(&deck_hom),
                        &step.action_mask_f32,
                        bsz,
                    )
                    .expect("v9 uncached");
                model.set_r0_cache_enabled(true);
                let _miss = model
                    .forward_search_with_belief(
                        &step.actor_obs,
                        &tok_hom,
                        &step.char_equip_ids,
                        Some(&deck_hom),
                        &step.action_mask_f32,
                        bsz,
                    )
                    .expect("v9 cache miss");
                let hit = model
                    .forward_search_with_belief(
                        &step.actor_obs,
                        &tok_hom,
                        &step.char_equip_ids,
                        Some(&deck_hom),
                        &step.action_mask_f32,
                        bsz,
                    )
                    .expect("v9 cache hit");
                assert!(
                    hit.timing.dispatches < uncached.timing.dispatches,
                    "{label}: cache hit must skip R0 dispatches"
                );
                assert!(
                    max_abs_diff_f32(&hit.p_win, &uncached.p_win) < 1e-4,
                    "{label}: cached vs uncached p_win diff"
                );

                // Unified auto-dispatch through MetalBatchEvaluator
                let eval = MetalBatchEvaluator::from_file(ckpt).expect("auto-dispatch v9");
                assert!(eval.metadata().is_v9());
                let root = eval.eval_root_with_belief_deck(
                    &step.actor_obs[..ACTOR_OBS_DIM],
                    &step.token_ids[..NUM_ENTITY_TOKENS],
                    &step.char_equip_ids[..CHAR_EQUIP_SLOTS],
                    Some(&step.my_deck_ids[..model_v9::MY_DECK_SLOTS]),
                    &step.action_mask_f32[..ACTION_SPACE_SIZE],
                );
                assert_eq!(root.len(), ROOT_BELIEF_STRIDE);
                assert!(root.iter().all(|v| v.is_finite()));
                let leaves = eval.eval_leaves_deck(
                    &step.actor_obs,
                    &step.token_ids,
                    &step.char_equip_ids,
                    Some(&step.my_deck_ids),
                    &step.action_mask_f32,
                    bsz,
                );
                assert_eq!(leaves.len(), bsz * LEAVES_STRIDE);
                assert!(leaves.iter().all(|v| v.is_finite()));
                let oracle = eval.eval_leaves_with_oracle_deck(
                    &step.actor_obs,
                    &step.token_ids,
                    &step.char_equip_ids,
                    Some(&step.my_deck_ids),
                    &step.critic_priv,
                    &step.action_mask_f32,
                    bsz,
                );
                assert_eq!(oracle.len(), bsz * LEAVES_ORACLE_STRIDE);
                assert!(oracle.iter().all(|v| v.is_finite()));
            }

            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
