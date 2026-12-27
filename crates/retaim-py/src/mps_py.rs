// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// PyO3 bridge for `retaim_search::mps_prior` (`U1Z2MpsModel` / `CachedMpsPrior`) with
// deterministic Elemental Blessing singleton repair (`<= 1` total Blessing across all
// `tag_bit::BLESSING` cards) and fail-closed `verify_deck_strict` share-code encoding.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use retaim_core::deck_pool::verify_deck_strict;
use retaim_core::rng::MinStdRng;
use retaim_core::share_code::encode_share_code;
use retaim_core::v2::generated::registry::REGISTRY_V2;
use retaim_core::v2::types::tag_bit;
use retaim_search::mps_prior::{
    CachedMpsPrior, forward_backward_exp_remaining_cached, load_cached_mps_prior,
    sample_exact_remaining_cached,
};

#[inline]
fn card_tags(oid: u32) -> u128 {
    REGISTRY_V2
        .find_entity(oid)
        .map_or(0, |di| REGISTRY_V2.entities[usize::from(di)].tags)
}

#[inline]
fn is_legend(oid: u32) -> bool {
    (card_tags(oid) & tag_bit::LEGEND) != 0
}

#[inline]
fn is_blessing(oid: u32) -> bool {
    (card_tags(oid) & tag_bit::BLESSING) != 0
}

fn parse_chars_3(chars: &[u32]) -> PyResult<[u32; 3]> {
    if chars.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "chars must have length 3, got {}",
            chars.len()
        )));
    }
    let team = [chars[0], chars[1], chars[2]];
    if team[0] == team[1] || team[0] == team[2] || team[1] == team[2] {
        return Err(PyValueError::new_err(format!(
            "chars must contain 3 distinct character IDs, got {team:?}"
        )));
    }
    for &cid in &team {
        if REGISTRY_V2.find_char(cid).is_none() {
            return Err(PyValueError::new_err(format!(
                "unknown character official_id: {cid}"
            )));
        }
    }
    Ok(team)
}

fn validate_kept_legal_for_team(
    team: [u32; 3],
    kept: &[u32],
    inner: &CachedMpsPrior,
) -> PyResult<()> {
    if kept.is_empty() {
        return Ok(());
    }
    let chain = inner.get_or_precontract(team);
    let (all_legal, _) = forward_backward_exp_remaining_cached(&chain, &[], false);
    let legal_set: HashSet<u32> = all_legal.into_iter().map(|(oid, _)| oid).collect();
    for &cid in kept {
        if !legal_set.contains(&cid) {
            return Err(PyValueError::new_err(format!(
                "kept_cards contains card {cid} that is illegal for team {team:?} or outside MPS vocabulary"
            )));
        }
    }
    Ok(())
}

fn build_seen_counts(kept: &[u32]) -> PyResult<(Vec<(u32, u8)>, bool, bool)> {
    if kept.len() > 30 {
        return Err(PyValueError::new_err(format!(
            "kept_cards length {} exceeds 30",
            kept.len()
        )));
    }
    let mut map: HashMap<u32, u8> = HashMap::new();
    let mut has_legend = false;
    let mut has_blessing = false;
    for &cid in kept {
        let e = map.entry(cid).or_insert(0);
        *e = e.saturating_add(1);
        if *e > 2 {
            return Err(PyValueError::new_err(format!(
                "kept_cards contains > 2 copies of card {cid}"
            )));
        }
        if is_legend(cid) {
            if has_legend {
                return Err(PyValueError::new_err(
                    "kept_cards contains > 1 Arcane Legend",
                ));
            }
            has_legend = true;
        }
        if is_blessing(cid) {
            if has_blessing {
                return Err(PyValueError::new_err(
                    "kept_cards contains > 1 Elemental Blessing",
                ));
            }
            has_blessing = true;
        }
    }
    let mut seen: Vec<(u32, u8)> = map.into_iter().collect();
    seen.sort_unstable_by_key(|&(cid, _)| cid);
    Ok((seen, has_legend, has_blessing))
}

/// Weighted draw without mutating `candidates`; returns `None` if all weights are zero.
fn weighted_pick_oid(candidates: &[(u32, f32)], rng: &mut MinStdRng) -> Option<u32> {
    let mut total = 0.0f64;
    for &(_, w) in candidates {
        if w.is_finite() && w > 0.0 {
            total += f64::from(w);
        }
    }
    if total <= 0.0 {
        return candidates.first().map(|&(c, _)| c);
    }
    // `MinStdRng::next_u32()` returns values in `[1, 2_147_483_646]` (`M = 2^31 - 1`).
    let mut target = (f64::from(rng.next_u32()) / 2_147_483_647.0) * total;
    for &(oid, w) in candidates {
        if w.is_finite() && w > 0.0 {
            target -= f64::from(w);
            if target <= 0.0 {
                return Some(oid);
            }
        }
    }
    candidates.last().map(|&(c, _)| c)
}

/// Python wrapper over `CachedMpsPrior` (`RMPS v1/v2`, `chi=8` or `chi=12`).
#[pyclass]
pub struct PyMpsPrior {
    inner: Arc<CachedMpsPrior>,
}

#[pymethods]
impl PyMpsPrior {
    /// Load and process-cache an RMPS binary (`runs/mps_prior_v2.bin` or `mps_prior_chi8.bin`).
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let inner = load_cached_mps_prior(Some(path))
            .ok_or_else(|| PyValueError::new_err(format!("failed to load RMPS prior: {path}")))?;
        Ok(Self { inner })
    }

    /// Return expected remaining card counts `(official_id, exp_remaining)` sorted descending
    /// for a 3-character team conditioned on optional `kept_cards`.
    #[pyo3(signature = (chars, kept_cards = None))]
    fn marginals(
        &self,
        chars: Vec<u32>,
        kept_cards: Option<Vec<u32>>,
    ) -> PyResult<Vec<(u32, f32)>> {
        let team = parse_chars_3(&chars)?;
        let kept = kept_cards.unwrap_or_default();
        let (seen, has_legend, has_blessing) = build_seen_counts(&kept)?;
        validate_kept_legal_for_team(team, &kept, &self.inner)?;
        let chain = self.inner.get_or_precontract(team);
        let (mut pairs, _log_z) = forward_backward_exp_remaining_cached(&chain, &seen, has_legend);
        if has_blessing {
            pairs.retain(|&(oid, _)| !is_blessing(oid));
        }
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(pairs)
    }

    /// Sample up to `num_decks` unique, tournament-strict 30-card share codes conditioned on
    /// `chars` (and optional `kept_cards` prefix). Automatically repairs any multi-Blessing draw
    /// (`> 1` total Elemental Blessing across `tag_bit::BLESSING`) from non-Blessing MPS marginals
    /// and validates every emitted deck via `verify_deck_strict`.
    #[pyo3(signature = (chars, num_decks, seed = 42, kept_cards = None))]
    fn sample_decks(
        &self,
        py: Python<'_>,
        chars: Vec<u32>,
        num_decks: usize,
        seed: u32,
        kept_cards: Option<Vec<u32>>,
    ) -> PyResult<Vec<String>> {
        if num_decks == 0 {
            return Ok(Vec::new());
        }
        let team = parse_chars_3(&chars)?;
        let kept = kept_cards.unwrap_or_default();
        let (seen, kept_has_legend, kept_has_blessing) = build_seen_counts(&kept)?;
        if kept.len() < 30 {
            validate_kept_legal_for_team(team, &kept, &self.inner)?;
        }
        let inner = Arc::clone(&self.inner);

        let out = py.detach(move || {
            let chain = inner.get_or_precontract(team);
            let (base_marginals, _log_z) =
                forward_backward_exp_remaining_cached(&chain, &seen, kept_has_legend);
            let mut rng = MinStdRng::new(seed.max(1));
            let mut unique_sigs: HashSet<[u32; 30]> = HashSet::with_capacity(num_decks);
            let mut codes: Vec<String> = Vec::with_capacity(num_decks);
            let max_attempts = num_decks.saturating_mul(8).max(32);

            for _ in 0..max_attempts {
                if codes.len() >= num_decks {
                    break;
                }
                let mut cards: Vec<u32> = Vec::with_capacity(30);
                cards.extend_from_slice(&kept);
                if cards.len() < 30 {
                    let rem =
                        sample_exact_remaining_cached(&chain, &seen, kept_has_legend, &mut rng);
                    cards.extend(rem);
                }
                if cards.len() != 30 {
                    continue;
                }

                // Deterministic Elemental Blessing repair: `RMPS v2` keeps all 11 Blessings in the
                // non-legend tail (`is_legend=0, max_copies=1`), so >1 distinct Blessings may be
                // drawn together. Keep at most 1 Blessing (preferring kept_cards) and refill from
                // legal non-Blessing/non-Legend MPS marginals.
                let blessing_positions: Vec<usize> = cards
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &cid)| is_blessing(cid).then_some(idx))
                    .collect();
                if blessing_positions.len() > 1 {
                    let keep_pos = if kept_has_blessing {
                        blessing_positions[0]
                    } else {
                        blessing_positions[rng.next_bound(blessing_positions.len())]
                    };
                    let drop_positions: Vec<usize> = blessing_positions
                        .into_iter()
                        .filter(|&p| p != keep_pos)
                        .collect();
                    let mut counts: HashMap<u32, u8> = HashMap::with_capacity(32);
                    for (idx, &cid) in cards.iter().enumerate() {
                        if !drop_positions.contains(&idx) {
                            *counts.entry(cid).or_insert(0) += 1;
                        }
                    }
                    let mut repaired = true;
                    for pos in drop_positions {
                        let refill: Vec<(u32, f32)> = base_marginals
                            .iter()
                            .copied()
                            .filter(|&(oid, _)| {
                                !is_blessing(oid)
                                    && !is_legend(oid)
                                    && counts.get(&oid).copied().unwrap_or(0) < 2
                            })
                            .map(|(oid, w)| (oid, w.max(1e-4)))
                            .collect();
                        let Some(new_oid) = weighted_pick_oid(&refill, &mut rng) else {
                            repaired = false;
                            break;
                        };
                        cards[pos] = new_oid;
                        *counts.entry(new_oid).or_insert(0) += 1;
                    }
                    if !repaired {
                        continue;
                    }
                }

                cards.sort_unstable();
                let Ok(arr): Result<[u32; 30], _> = cards.try_into() else {
                    continue;
                };
                if unique_sigs.contains(&arr) {
                    continue;
                }
                if verify_deck_strict(&REGISTRY_V2, &team, &arr).is_err() {
                    continue;
                }
                if let Ok(code) = encode_share_code(&team, &arr) {
                    unique_sigs.insert(arr);
                    codes.push(code);
                }
            }
            codes
        });
        Ok(out)
    }
}
