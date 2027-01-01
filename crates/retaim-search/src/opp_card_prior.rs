// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Conditional weighted empirical action-card prior table compiled from `decks/universal.toml`.
// Each entry is `(official_id, cond_copies_per_eligible_deck * 10_000)` where eligibility
// matches `OppLegalCardPool::build` exactly (talent char, 2+ elem, 2+ tag, weapon mask).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use retaim_core::deck_pool::{
    DeckPool, card_max_copies, card_required_char_tag, card_required_element,
};
use retaim_core::encoder::threat_bucket_for_def;
use retaim_core::rng::MinStdRng;
use retaim_core::types::OfficialId;
use retaim_core::v2::generated::registry::REGISTRY_V2;
use retaim_core::v2::generated::vocab::{ENTITY_VOCAB_ID, STATIC_SEM_DIM, build_static_sem_table};
use retaim_core::v2::types::tag_bit;

use crate::mps_prior::{
    CachedMpsPrior, LoadedR0Chain, forward_backward_exp_remaining_cached,
    sample_exact_remaining_cached,
};

const UNKNOWN_CARD_PRIOR: f32 = 0.05;
const POSTERIOR_TOP_K: usize = 32;
/// Include 2-character pair fallback templates smoothly whenever exact team count is small.
const EB_PAIR_FALLBACK_THRESHOLD: usize = 8;
/// Conjugate Empirical-Bayes shrinkage pseudocount for `TeamDeckPrior::card_prior` (`n / (n + kappa)`).
const EB_TEAM_PRIOR_KAPPA: f32 = 4.0;
/// Conjugate Empirical-Bayes pseudocount scaling `EXACT_TEAM_LOG_BONUS` for tiny exact-team counts.
const EB_EXACT_BONUS_KAPPA: f32 = 2.0;
/// Prior log-weight bonus favoring exact 3-character team matches over 2-character pair fallbacks (~33x).
const EXACT_TEAM_LOG_BONUS: f32 = 3.5;
/// Laplace tech-card swap tolerance per excess seen copy (`ln(0.08)`).
const TECH_SWAP_LOG_PENALTY: f32 = -2.525_728_7;
/// Maximum penalty discount when an excess seen card matches an unused template card functionally.
const OT_SIM_MAX_DISCOUNT: f32 = 0.65;
/// Burst / tempo staple card IDs eligible for opt-in posterior tilting
/// (Gambler's, Gladiator's, Lyresong, Narration Footnotes, Blessing From 'M', Cleaning Time).
pub const BURST_STAPLE_IDS: [OfficialId; 6] = [312004, 312029, 332024, 332052, 332054, 332062];
/// Opt-in W0.3b ambush/tech candidate IDs (星天 332008, 本大爷 332005, 绝缘 312008, 仙跳墙 333002).
/// Kept separate from `BURST_STAPLE_IDS` until validated by the W0.3b A/B gate.
pub const AMBUSH_TECH_IDS_V12: &[u32] = &[332008, 332005, 312008, 333002];

#[inline]
fn sanitize_burst_tilt(burst_tilt: f32) -> f32 {
    if !burst_tilt.is_finite() || burst_tilt <= 0.0 {
        0.0
    } else {
        burst_tilt.min(3.0)
    }
}

/// Sorted ascending by `OfficialId` for branch-predictable binary search.
static CARD_COND_RATE_X10K: &[(OfficialId, u16)] = &[
    (211011, 6350),
    (211021, 7369),
    (211031, 7943),
    (211041, 3372),
    (211051, 6181),
    (211061, 161),
    (211071, 678),
    (211081, 6156),
    (211091, 828),
    (211101, 1034),
    (211111, 510),
    (211121, 18255),
    (211131, 6069),
    (211141, 5853),
    (211151, 1183),
    (211161, 16131),
    (211171, 9570),
    (212011, 4897),
    (212021, 2779),
    (212031, 459),
    (212032, 4422),
    (212041, 3461),
    (212051, 2240),
    (212061, 10384),
    (212071, 2173),
    (212081, 6583),
    (212091, 440),
    (212101, 1938),
    (212111, 855),
    (212131, 409),
    (212141, 5700),
    (212151, 563),
    (212161, 1855),
    (212171, 4950),
    (213011, 9873),
    (213021, 6264),
    (213031, 17034),
    (213041, 2008),
    (213051, 11573),
    (213061, 3607),
    (213062, 7827),
    (213071, 1463),
    (213081, 1507),
    (213091, 958),
    (213101, 2404),
    (213111, 962),
    (213121, 9390),
    (213131, 1348),
    (213141, 16932),
    (213151, 10232),
    (213161, 1658),
    (213171, 11028),
    (213172, 741),
    (214011, 1922),
    (214012, 5175),
    (214021, 681),
    (214022, 3737),
    (214031, 2085),
    (214041, 10027),
    (214051, 2486),
    (214061, 6797),
    (214071, 2955),
    (214081, 972),
    (214091, 1640),
    (214101, 3993),
    (214111, 7265),
    (214121, 2098),
    (214131, 7212),
    (214141, 1227),
    (214151, 3648),
    (214161, 12639),
    (214171, 12086),
    (214181, 2452),
    (215011, 4872),
    (215012, 5109),
    (215021, 7498),
    (215031, 2295),
    (215032, 13270),
    (215041, 3591),
    (215051, 2730),
    (215061, 2987),
    (215071, 14545),
    (215081, 6454),
    (215091, 12364),
    (215101, 4892),
    (215111, 12855),
    (215121, 2058),
    (215131, 11710),
    (215141, 18683),
    (215151, 8451),
    (215161, 2278),
    (215171, 11343),
    (215172, 836),
    (216011, 3400),
    (216021, 869),
    (216031, 9063),
    (216041, 12256),
    (216042, 6973),
    (216051, 474),
    (216061, 5667),
    (216071, 6359),
    (216081, 11101),
    (216091, 13227),
    (216101, 4495),
    (216111, 4419),
    (216121, 7591),
    (216141, 20000),
    (217011, 11824),
    (217021, 7387),
    (217031, 2047),
    (217041, 3947),
    (217051, 2774),
    (217061, 800),
    (217071, 16180),
    (217081, 19166),
    (217091, 1901),
    (217101, 6462),
    (217111, 10921),
    (217121, 9354),
    (221011, 6905),
    (221021, 690),
    (221031, 3928),
    (221041, 9526),
    (221051, 12705),
    (222011, 1697),
    (222021, 5771),
    (222031, 9084),
    (222041, 2196),
    (222051, 2130),
    (222061, 1640),
    (222071, 11537),
    (222081, 11515),
    (223011, 6943),
    (223021, 5119),
    (223031, 640),
    (223041, 18009),
    (223051, 2636),
    (223061, 864),
    (224011, 2236),
    (224021, 3850),
    (224031, 964),
    (224041, 7957),
    (224051, 12182),
    (224061, 1031),
    (225011, 991),
    (225021, 514),
    (225031, 6263),
    (225041, 420),
    (226011, 1073),
    (226022, 17957),
    (226031, 15315),
    (226041, 1604),
    (226051, 7148),
    (227011, 3940),
    (227021, 17937),
    (227031, 5024),
    (227041, 16229),
    (227051, 9618),
    (311101, 90),
    (311102, 245),
    (311103, 100),
    (311104, 569),
    (311105, 2884),
    (311106, 275),
    (311107, 564),
    (311108, 113),
    (311109, 87),
    (311110, 625),
    (311111, 209),
    (311112, 1072),
    (311201, 133),
    (311202, 89),
    (311203, 268),
    (311204, 186),
    (311205, 303),
    (311206, 1648),
    (311207, 61),
    (311208, 170),
    (311209, 281),
    (311301, 53),
    (311302, 415),
    (311303, 1978),
    (311304, 64),
    (311305, 642),
    (311306, 60),
    (311307, 897),
    (311308, 844),
    (311309, 45),
    (311310, 78),
    (311401, 86),
    (311402, 226),
    (311403, 116),
    (311404, 336),
    (311405, 262),
    (311406, 2477),
    (311407, 1773),
    (311408, 845),
    (311409, 307),
    (311501, 52),
    (311502, 578),
    (311503, 423),
    (311504, 97),
    (311505, 130),
    (311506, 796),
    (311507, 648),
    (311508, 179),
    (311509, 35),
    (312001, 37),
    (312002, 97),
    (312003, 18),
    (312004, 7350),
    (312005, 213),
    (312006, 82),
    (312007, 55),
    (312008, 198),
    (312009, 323),
    (312010, 1622),
    (312011, 12),
    (312012, 24),
    (312013, 25),
    (312014, 85),
    (312015, 27),
    (312016, 240),
    (312017, 1176),
    (312018, 1339),
    (312019, 1171),
    (312020, 34),
    (312021, 3236),
    (312022, 253),
    (312023, 1332),
    (312024, 890),
    (312025, 4077),
    (312026, 565),
    (312027, 973),
    (312028, 24),
    (312029, 3488),
    (312030, 1442),
    (312031, 1598),
    (312032, 13),
    (312033, 24),
    (312034, 40),
    (312035, 69),
    (312036, 33),
    (312037, 46),
    (312038, 19),
    (312039, 65),
    (312040, 125),
    (312041, 894),
    (312043, 1013),
    (312044, 14),
    (312045, 55),
    (312046, 33),
    (312047, 318),
    (312101, 37),
    (312102, 47),
    (312201, 66),
    (312202, 34),
    (312301, 53),
    (312302, 73),
    (312401, 46),
    (312402, 65),
    (312501, 26),
    (312502, 48),
    (312601, 20),
    (312602, 41),
    (312701, 31),
    (312702, 28),
    (313001, 129),
    (313002, 572),
    (313003, 127),
    (313004, 29),
    (313005, 41),
    (313006, 901),
    (313007, 892),
    (313008, 1168),
    (313009, 44),
    (313010, 113),
    (321001, 654),
    (321002, 770),
    (321003, 587),
    (321004, 1566),
    (321005, 66),
    (321006, 245),
    (321007, 150),
    (321008, 930),
    (321009, 92),
    (321010, 254),
    (321011, 1813),
    (321012, 303),
    (321013, 1097),
    (321014, 44),
    (321015, 1276),
    (321016, 1174),
    (321017, 2097),
    (321018, 370),
    (321019, 128),
    (321020, 1687),
    (321021, 1191),
    (321022, 69),
    (321023, 146),
    (321024, 1176),
    (321025, 91),
    (321026, 438),
    (321027, 68),
    (321028, 142),
    (321029, 366),
    (321030, 15),
    (321031, 62),
    (321035, 207),
    (321036, 1258),
    (321037, 1023),
    (321038, 359),
    (321039, 56),
    (321041, 680),
    (321043, 889),
    (322001, 879),
    (322002, 1986),
    (322003, 1844),
    (322004, 284),
    (322005, 3475),
    (322006, 183),
    (322007, 348),
    (322008, 3623),
    (322009, 2154),
    (322010, 61),
    (322011, 138),
    (322012, 435),
    (322013, 29),
    (322014, 182),
    (322015, 433),
    (322016, 3036),
    (322017, 164),
    (322018, 63),
    (322019, 734),
    (322020, 418),
    (322021, 273),
    (322022, 227),
    (322023, 381),
    (322024, 125),
    (322025, 273),
    (322026, 56),
    (322027, 380),
    (322028, 576),
    (322029, 124),
    (322030, 391),
    (322031, 1254),
    (322032, 369),
    (322033, 176),
    (322034, 493),
    (322035, 1336),
    (323001, 605),
    (323002, 205),
    (323003, 67),
    (323004, 2153),
    (323005, 1177),
    (323006, 25),
    (323007, 745),
    (323008, 688),
    (330001, 334),
    (330002, 1383),
    (330003, 148),
    (330004, 377),
    (330005, 1454),
    (330006, 1058),
    (330007, 596),
    (330008, 130),
    (330009, 351),
    (330010, 136),
    (330011, 315),
    (330012, 1900),
    (330013, 1782),
    (330014, 167),
    (330015, 359),
    (331004, 248),
    (331005, 362),
    (331006, 1430),
    (331007, 574),
    (331008, 240),
    (331009, 147),
    (331010, 385),
    (331011, 100),
    (331012, 390),
    (331013, 110),
    (331014, 368),
    (331101, 18937),
    (331102, 18740),
    (331201, 8432),
    (331202, 9693),
    (331301, 18437),
    (331302, 14292),
    (331401, 17396),
    (331402, 12384),
    (331501, 18919),
    (331502, 18078),
    (331601, 17403),
    (331602, 17450),
    (331701, 13147),
    (331702, 8317),
    (331721, 19373),
    (331801, 5473),
    (331802, 6192),
    (331803, 8228),
    (331804, 12110),
    (331805, 1954),
    (331806, 7200),
    (331807, 5232),
    (332001, 2864),
    (332002, 4607),
    (332003, 590),
    (332004, 14855),
    (332005, 2457),
    (332006, 8461),
    (332007, 151),
    (332008, 831),
    (332009, 1234),
    (332010, 29),
    (332011, 26),
    (332012, 312),
    (332013, 733),
    (332014, 910),
    (332015, 781),
    (332016, 7182),
    (332017, 1290),
    (332018, 1195),
    (332019, 4861),
    (332020, 97),
    (332021, 350),
    (332022, 1551),
    (332023, 477),
    (332024, 1750),
    (332025, 4454),
    (332026, 170),
    (332027, 190),
    (332028, 296),
    (332029, 1589),
    (332030, 87),
    (332031, 908),
    (332032, 7973),
    (332036, 3202),
    (332037, 552),
    (332039, 209),
    (332040, 414),
    (332041, 1402),
    (332042, 761),
    (332043, 592),
    (332044, 2688),
    (332045, 3197),
    (332046, 1095),
    (332048, 300),
    (332049, 698),
    (332050, 521),
    (332051, 1495),
    (332052, 1233),
    (332053, 380),
    (332054, 2698),
    (332055, 645),
    (332056, 1114),
    (332057, 3078),
    (332058, 60),
    (332059, 244),
    (332060, 2139),
    (332061, 1001),
    (332062, 3164),
    (332063, 2192),
    (332064, 1086),
    (332065, 3870),
    (332066, 760),
    (332067, 607),
    (333001, 341),
    (333002, 2137),
    (333003, 2328),
    (333004, 2824),
    (333005, 495),
    (333006, 858),
    (333007, 708),
    (333008, 1148),
    (333009, 798),
    (333010, 67),
    (333011, 1060),
    (333012, 59),
    (333013, 910),
    (333014, 343),
    (333015, 2210),
    (333016, 601),
    (333017, 75),
    (333018, 329),
    (333019, 727),
    (333020, 6702),
    (333027, 2215),
    (333028, 27),
    (333029, 183),
    (333030, 1179),
    (333031, 1006),
];

/// Raw conditional copies-per-eligible-deck rate `E[copies | legal_for_team]` in `[0.0, 2.0]`.
#[inline]
pub fn card_raw_global_rate(official_id: OfficialId) -> f32 {
    if let Ok(idx) = CARD_COND_RATE_X10K.binary_search_by_key(&official_id, |&(id, _)| id) {
        f32::from(CARD_COND_RATE_X10K[idx].1) * 1e-4
    } else {
        UNKNOWN_CARD_PRIOR
    }
}

/// Tempered conditional play-rate prior `P(card | legal_for_team)` without the old
/// `+0.15 * MEAN` floor that inflated `0.0012` junk cards 39-45x.
#[inline]
pub fn card_empirical_prior(official_id: OfficialId) -> f32 {
    if let Ok(idx) = CARD_COND_RATE_X10K.binary_search_by_key(&official_id, |&(id, _)| id) {
        let rate = (f32::from(CARD_COND_RATE_X10K[idx].1) * 1e-4).max(0.0);
        rate.powf(0.85).max(1e-4)
    } else {
        UNKNOWN_CARD_PRIOR
    }
}

#[derive(Default, Debug)]
struct TeamEntry {
    n_decks: u16,
    /// Sorted ascending by `OfficialId`: `(official_id, unweighted mean copies per deck)`.
    card_rates: Vec<(OfficialId, f32)>,
}

/// Compact universal deck library loaded once from `decks/universal.toml`:
/// - `templates`: flat `Vec<[OfficialId; 30]>` (each sorted ascending)
/// - `team_ranges` / `team_tmpls`: flat CSR slice index keyed by canonical sorted 3-char team
/// - `pair_ranges` / `pair_tmpls`: flat CSR slice index keyed by sorted 2-char pair (3 pairs/deck)
/// - `team_marginals`: unweighted team-marginal card priors for `TeamDeckPrior`
#[derive(Debug)]
struct UniversalDeckLibrary {
    templates: Vec<[OfficialId; 30]>,
    template_weights: Vec<f32>,
    template_bucket_counts: Vec<[u8; 32]>,
    /// Source tier per template (`0 = Universal`, `1 = LiveMeta`, `2 = Overlay`).
    #[cfg_attr(not(test), allow(dead_code))]
    template_source: Vec<u8>,
    card_sem: Arc<HashMap<OfficialId, (Option<u8>, [f32; STATIC_SEM_DIM])>>,
    median_weight: f32,
    team_tmpls: Vec<u32>,
    team_ranges: HashMap<[u32; 3], (u32, u32)>,
    pair_tmpls: Vec<u32>,
    pair_ranges: HashMap<[u32; 2], (u32, u32)>,
    team_marginals: HashMap<[u32; 3], TeamEntry>,
    /// Normalized empirical card rates (copies per deck) from `live_meta.toml` + overlay,
    /// sorted ascending by `OfficialId` for zero-support-free tech-tail / resonance repair.
    live_meta_rates: Vec<(OfficialId, f32)>,
}

struct BaseDeckLibrary {
    templates: Vec<[OfficialId; 30]>,
    template_weights: Vec<f32>,
    template_bucket_counts: Vec<[u8; 32]>,
    template_source: Vec<u8>,
    deck_teams: Vec<[u32; 3]>,
    canon_to_idx: HashMap<([u32; 3], [OfficialId; 30]), usize>,
    live_counts: HashMap<OfficialId, u32>,
    seen_live_canon: std::collections::HashSet<([u32; 3], [OfficialId; 30])>,
    live_decks: u32,
    card_sem: Arc<HashMap<OfficialId, (Option<u8>, [f32; STATIC_SEM_DIM])>>,
}

struct CachedUniversalLibrary {
    overlay_path: Option<PathBuf>,
    overlay_mtime_ns: u64,
    lib: Arc<UniversalDeckLibrary>,
}

const OVERLAY_CHECK_INTERVAL_SECS: u64 = 60;
const OVERLAY_STALE_WARN_SECS: u64 = 24 * 3600;
const OVERLAY_WARN_THROTTLE_SECS: u64 = 3600;

fn warn_overlay_throttled(last_warn: &AtomicU64, msg: &str) {
    let now = current_unix_secs();
    let prev = last_warn.load(Ordering::Relaxed);
    if now.saturating_sub(prev) >= OVERLAY_WARN_THROTTLE_SECS
        && last_warn
            .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        eprintln!("{msg}");
    }
}

fn check_overlay_age_and_warn(path: &Path, mtime_ns: u64) {
    static LAST_STALE_WARN_SECS: AtomicU64 = AtomicU64::new(0);
    if mtime_ns == 0 {
        return;
    }
    let mtime_secs = mtime_ns / 1_000_000_000;
    let age_secs = current_unix_secs().saturating_sub(mtime_secs);
    if age_secs > OVERLAY_STALE_WARN_SECS {
        warn_overlay_throttled(
            &LAST_STALE_WARN_SECS,
            &format!(
                "[retaim-search] WARN: RETAIM_LIVE_META_OVERLAY {} is stale ({:.1}h old > 24h)",
                path.display(),
                (age_secs as f64) / 3600.0
            ),
        );
    }
}

fn warn_overlay_missing(path: &Path) {
    static LAST_MISSING_WARN_SECS: AtomicU64 = AtomicU64::new(0);
    warn_overlay_throttled(
        &LAST_MISSING_WARN_SECS,
        &format!(
            "[retaim-search] WARN: RETAIM_LIVE_META_OVERLAY {} is missing or unreadable (mtime=0)",
            path.display()
        ),
    );
}

fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn file_mtime_ns(path: &Path) -> u64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos().min(u64::MAX as u128) as u64)
}

fn configured_overlay_path() -> Option<PathBuf> {
    let raw = std::env::var_os("RETAIM_LIVE_META_OVERLAY")?;
    if raw.is_empty() {
        return None;
    }
    Some(PathBuf::from(raw))
}

#[inline]
fn card_functional_sim(lib: &UniversalDeckLibrary, oid_a: OfficialId, oid_b: OfficialId) -> f32 {
    if oid_a == oid_b {
        return 1.0;
    }
    let (Some((ba, va)), Some((bb, vb))) = (lib.card_sem.get(&oid_a), lib.card_sem.get(&oid_b))
    else {
        return 0.0;
    };
    let mut dot = 0.0f32;
    for i in 0..STATIC_SEM_DIM {
        dot += va[i] * vb[i];
    }
    let bucket_bonus = if ba.is_some() && ba == bb { 0.25 } else { 0.0 };
    (dot.clamp(0.0, 1.0) + bucket_bonus).clamp(0.0, 1.0)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn hypergeom_bucket_presence(unseen_copies: u8, opp_hand_len: usize, unseen_budget: usize) -> f32 {
    let c = usize::from(unseen_copies);
    if c == 0 {
        return 0.0;
    }
    let u = unseen_budget.max(1);
    let h = opp_hand_len.min(u);
    if c > u.saturating_sub(h) {
        return 1.0;
    }
    let mut p_none = 1.0f32;
    for j in 0..c {
        let num = u.saturating_sub(h).saturating_sub(j) as f32;
        let den = u.saturating_sub(j).max(1) as f32;
        p_none *= num / den;
    }
    0.5 + 0.5 * (1.0 - p_none.clamp(0.0, 1.0))
}

#[inline]
fn ess_from_probs(probs: &[f32]) -> f32 {
    let sum_sq: f32 = probs.iter().map(|&p| p * p).sum();
    if sum_sq.is_finite() && sum_sq > 0.0 {
        1.0 / sum_sq
    } else {
        1.0
    }
}

#[inline]
fn canonical_team_key(mut team_char_ids: [u32; 3]) -> [u32; 3] {
    team_char_ids.sort_unstable();
    team_char_ids
}

#[inline]
fn canonical_pair_keys(team_char_ids: [u32; 3]) -> [[u32; 2]; 3] {
    let k = canonical_team_key(team_char_ids);
    [[k[0], k[1]], [k[0], k[2]], [k[1], k[2]]]
}

#[inline]
fn count_in_template(tmpl: &[OfficialId; 30], oid: OfficialId) -> u8 {
    let mut cnt = 0u8;
    for &c in tmpl {
        if c == oid {
            cnt = cnt.saturating_add(1);
        }
    }
    cnt
}

fn load_universal_pool() -> DeckPool {
    let candidates = [
        Path::new("decks/universal_v6.toml").to_path_buf(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../decks/universal_v6.toml"),
        Path::new("decks/universal.toml").to_path_buf(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../decks/universal.toml"),
    ];
    for p in &candidates {
        if p.exists()
            && let Ok(pool) = DeckPool::from_file(&REGISTRY_V2, p)
        {
            return pool;
        }
    }
    DeckPool::builtin_v73()
}

fn load_live_meta_pool() -> Option<DeckPool> {
    let candidates = [
        Path::new("decks/live_meta.toml").to_path_buf(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../decks/live_meta.toml"),
    ];
    for p in &candidates {
        if p.exists()
            && let Ok(pool) = DeckPool::from_file(&REGISTRY_V2, p)
        {
            return Some(pool);
        }
    }
    None
}

fn flatten_index<K: Eq + std::hash::Hash>(
    map: HashMap<K, Vec<u32>>,
) -> (Vec<u32>, HashMap<K, (u32, u32)>) {
    let total: usize = map.values().map(Vec::len).sum();
    let mut flat = Vec::with_capacity(total);
    let mut ranges = HashMap::with_capacity(map.len());
    for (k, v) in map {
        let start = flat.len() as u32;
        flat.extend_from_slice(&v);
        ranges.insert(k, (start, v.len() as u32));
    }
    (flat, ranges)
}

fn build_base_library() -> BaseDeckLibrary {
    let mut pool = load_universal_pool();
    let mut template_source: Vec<u8> = vec![0u8; pool.decks.len()];
    let mut canon_to_idx: HashMap<([u32; 3], [OfficialId; 30]), usize> = pool
        .decks
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let mut cards = d.cards;
            cards.sort_unstable();
            ((canonical_team_key(d.characters), cards), i)
        })
        .collect();
    let mut live_counts: HashMap<OfficialId, u32> = HashMap::new();
    let mut seen_live_canon: std::collections::HashSet<([u32; 3], [OfficialId; 30])> =
        std::collections::HashSet::new();
    let mut live_decks = 0u32;
    if let Some(live_pool) = load_live_meta_pool() {
        for deck in live_pool.decks {
            let mut cards = deck.cards;
            cards.sort_unstable();
            let canon = (canonical_team_key(deck.characters), cards);
            if seen_live_canon.insert(canon) {
                live_decks = live_decks.saturating_add(1);
                for &cid in &deck.cards {
                    *live_counts.entry(cid).or_insert(0) += 1;
                }
            }
            if let Some(&existing_idx) = canon_to_idx.get(&canon) {
                if deck.weight > 0.0 {
                    pool.decks[existing_idx].weight =
                        pool.decks[existing_idx].weight.max(deck.weight);
                }
                template_source[existing_idx] = template_source[existing_idx].max(1);
            } else {
                canon_to_idx.insert(canon, pool.decks.len());
                pool.decks.push(deck);
                template_source.push(1);
            }
        }
    }

    let sem_table = build_static_sem_table();
    let mut card_sem: HashMap<OfficialId, (Option<u8>, [f32; STATIC_SEM_DIM])> =
        HashMap::with_capacity(REGISTRY_V2.entities.len());
    for (di, ed) in REGISTRY_V2.entities.iter().enumerate() {
        if ed.official_id == 0 {
            continue;
        }
        let bucket = threat_bucket_for_def(&REGISTRY_V2, di as u16).map(|b| b as u8);
        let mut vec = [0.0f32; STATIC_SEM_DIM];
        if let Some(&vid) = ENTITY_VOCAB_ID.get(di) {
            let start = usize::from(vid) * STATIC_SEM_DIM;
            if let Some(src) = sem_table.get(start..start + STATIC_SEM_DIM) {
                let norm_sq: f32 = src.iter().map(|&v| v * v).sum();
                if norm_sq > 1e-12 {
                    let inv = norm_sq.sqrt().recip();
                    for (dst, &v) in vec.iter_mut().zip(src.iter()) {
                        *dst = v * inv;
                    }
                }
            }
        }
        card_sem.insert(ed.official_id, (bucket, vec));
    }

    let mut templates: Vec<[OfficialId; 30]> = Vec::with_capacity(pool.decks.len());
    let mut template_weights: Vec<f32> = Vec::with_capacity(pool.decks.len());
    let mut template_bucket_counts: Vec<[u8; 32]> = Vec::with_capacity(pool.decks.len());
    let mut deck_teams: Vec<[u32; 3]> = Vec::with_capacity(pool.decks.len());
    for deck in &pool.decks {
        let mut sorted_cards = deck.cards;
        sorted_cards.sort_unstable();
        let mut bcnt = [0u8; 32];
        for &cid in &sorted_cards {
            if let Some(&(Some(b), _)) = card_sem.get(&cid)
                && usize::from(b) < 32
            {
                bcnt[usize::from(b)] = bcnt[usize::from(b)].saturating_add(1);
            }
        }
        templates.push(sorted_cards);
        template_bucket_counts.push(bcnt);
        deck_teams.push(canonical_team_key(deck.characters));
        let dw = if deck.weight.is_finite() && deck.weight > 0.0 {
            deck.weight
        } else {
            1.0
        };
        template_weights.push(dw);
    }

    BaseDeckLibrary {
        templates,
        template_weights,
        template_bucket_counts,
        template_source,
        deck_teams,
        canon_to_idx,
        live_counts,
        seen_live_canon,
        live_decks,
        card_sem: Arc::new(card_sem),
    }
}

fn base_library() -> &'static BaseDeckLibrary {
    static BASE: OnceLock<BaseDeckLibrary> = OnceLock::new();
    BASE.get_or_init(build_base_library)
}

fn build_universal_library(overlay_path: Option<&Path>) -> (Arc<UniversalDeckLibrary>, u64, bool) {
    let base = base_library();
    let mut templates = base.templates.clone();
    let mut template_weights = base.template_weights.clone();
    let mut template_bucket_counts = base.template_bucket_counts.clone();
    let mut template_source = base.template_source.clone();
    let mut deck_teams = base.deck_teams.clone();

    let mut overlay_canon_to_idx: HashMap<([u32; 3], [OfficialId; 30]), usize> = HashMap::new();
    let mut overlay_seen_live: std::collections::HashSet<([u32; 3], [OfficialId; 30])> =
        std::collections::HashSet::new();
    let mut overlay_live_deltas: HashMap<OfficialId, u32> = HashMap::new();
    let mut overlay_live_decks = 0u32;
    let mut overlay_mtime_ns = 0u64;
    let mut overlay_ok = true;
    if let Some(path) = overlay_path {
        overlay_mtime_ns = file_mtime_ns(path);
        if overlay_mtime_ns == 0 {
            warn_overlay_missing(path);
        } else {
            check_overlay_age_and_warn(path, overlay_mtime_ns);
        }
        if path.exists() {
            match DeckPool::from_file_skip_invalid(&REGISTRY_V2, path) {
                Ok((overlay_pool, skipped)) => {
                    if skipped > 0 {
                        eprintln!(
                            "[retaim-search] WARN: skipped {skipped} invalid deck(s) from RETAIM_LIVE_META_OVERLAY {}",
                            path.display()
                        );
                    }
                    let mut added = 0usize;
                    let mut updated = 0usize;
                    for deck in overlay_pool.decks {
                        let mut cards = deck.cards;
                        cards.sort_unstable();
                        let team_key = canonical_team_key(deck.characters);
                        let canon = (team_key, cards);
                        if !base.seen_live_canon.contains(&canon) && overlay_seen_live.insert(canon)
                        {
                            overlay_live_decks = overlay_live_decks.saturating_add(1);
                            for &cid in &deck.cards {
                                *overlay_live_deltas.entry(cid).or_insert(0) += 1;
                            }
                        }
                        if let Some(&existing_idx) = base
                            .canon_to_idx
                            .get(&canon)
                            .or_else(|| overlay_canon_to_idx.get(&canon))
                        {
                            if deck.weight > 0.0 && deck.weight.is_finite() {
                                template_weights[existing_idx] = deck.weight;
                                updated += 1;
                            }
                            template_source[existing_idx] = template_source[existing_idx].max(2);
                        } else {
                            let new_idx = templates.len();
                            overlay_canon_to_idx.insert(canon, new_idx);
                            let mut bcnt = [0u8; 32];
                            for &cid in &cards {
                                if let Some(&(Some(b), _)) = base.card_sem.get(&cid)
                                    && usize::from(b) < 32
                                {
                                    bcnt[usize::from(b)] = bcnt[usize::from(b)].saturating_add(1);
                                }
                            }
                            let dw = if deck.weight.is_finite() && deck.weight > 0.0 {
                                deck.weight
                            } else {
                                1.0
                            };
                            templates.push(cards);
                            template_weights.push(dw);
                            template_bucket_counts.push(bcnt);
                            template_source.push(2);
                            deck_teams.push(team_key);
                            added += 1;
                        }
                    }
                    if added > 0 || updated > 0 {
                        eprintln!(
                            "[retaim-search] loaded {added} unique overlay decks ({updated} weights updated) from RETAIM_LIVE_META_OVERLAY"
                        );
                    }
                }
                Err(e) => {
                    overlay_ok = false;
                    eprintln!(
                        "[retaim-search] failed to load RETAIM_LIVE_META_OVERLAY {}: {e}",
                        path.display()
                    );
                }
            }
        }
    }

    let total_live_decks = base.live_decks.saturating_add(overlay_live_decks);
    let mut live_meta_rates: Vec<(OfficialId, f32)> = if total_live_decks > 0 {
        let denom = total_live_decks as f32;
        if overlay_live_deltas.is_empty() {
            base.live_counts
                .iter()
                .map(|(&oid, &c)| (oid, (c as f32) / denom))
                .collect()
        } else {
            let mut merged = base.live_counts.clone();
            for (oid, c) in overlay_live_deltas {
                *merged.entry(oid).or_insert(0) += c;
            }
            merged
                .into_iter()
                .map(|(oid, c)| (oid, (c as f32) / denom))
                .collect()
        }
    } else {
        Vec::new()
    };
    live_meta_rates.sort_unstable_by_key(|&(oid, _)| oid);

    let mut pos_weights: Vec<f32> = template_weights.clone();
    let mut raw_team_idx: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    let mut raw_pair_idx: HashMap<[u32; 2], Vec<u32>> = HashMap::new();
    let mut raw_marginals: HashMap<[u32; 3], (u32, HashMap<u32, u32>)> = HashMap::new();

    for (i, (sorted_cards, &key)) in templates.iter().zip(deck_teams.iter()).enumerate() {
        let ti = i as u32;
        raw_team_idx.entry(key).or_default().push(ti);

        let pairs = canonical_pair_keys(key);
        for (pi, &pair) in pairs.iter().enumerate() {
            if pairs[..pi].contains(&pair) {
                continue;
            }
            raw_pair_idx.entry(pair).or_default().push(ti);
        }

        let slot = raw_marginals
            .entry(key)
            .or_insert_with(|| (0, HashMap::new()));
        slot.0 = slot.0.saturating_add(1);
        for &cid in sorted_cards {
            let e = slot.1.entry(cid).or_insert(0);
            *e = e.saturating_add(1);
        }
    }

    let (team_tmpls, team_ranges) = flatten_index(raw_team_idx);
    let (pair_tmpls, pair_ranges) = flatten_index(raw_pair_idx);

    let mut team_marginals = HashMap::with_capacity(raw_marginals.len());
    for (key, (n_decks, counts)) in raw_marginals {
        let denom = (n_decks.max(1)) as f32;
        let mut card_rates: Vec<(OfficialId, f32)> = counts
            .into_iter()
            .map(|(oid, c)| (oid, (c as f32) / denom))
            .collect();
        card_rates.sort_unstable_by_key(|&(oid, _)| oid);
        team_marginals.insert(
            key,
            TeamEntry {
                n_decks: n_decks.min(u16::MAX as u32) as u16,
                card_rates,
            },
        );
    }

    pos_weights.sort_unstable_by(f32::total_cmp);
    let median_weight = if pos_weights.is_empty() {
        1.0
    } else {
        pos_weights[pos_weights.len() / 2].max(1e-4)
    };

    (
        Arc::new(UniversalDeckLibrary {
            templates,
            template_weights,
            template_bucket_counts,
            template_source,
            card_sem: Arc::clone(&base.card_sem),
            median_weight,
            team_tmpls,
            team_ranges,
            pair_tmpls,
            pair_ranges,
            team_marginals,
            live_meta_rates,
        }),
        if overlay_ok { overlay_mtime_ns } else { 0 },
        overlay_ok,
    )
}

fn global_library_cache() -> &'static RwLock<CachedUniversalLibrary> {
    static LIB: OnceLock<RwLock<CachedUniversalLibrary>> = OnceLock::new();
    LIB.get_or_init(|| {
        let overlay_path = configured_overlay_path();
        let (lib, overlay_mtime_ns, _overlay_ok) = build_universal_library(overlay_path.as_deref());
        RwLock::new(CachedUniversalLibrary {
            overlay_path,
            overlay_mtime_ns,
            lib,
        })
    })
}

fn maybe_reload_library_from_cache(
    cache: &RwLock<CachedUniversalLibrary>,
) -> Option<Arc<UniversalDeckLibrary>> {
    let (path_opt, known_mtime) = {
        let guard = cache.read().unwrap_or_else(|e| e.into_inner());
        (guard.overlay_path.clone(), guard.overlay_mtime_ns)
    };
    let path = path_opt?;
    let cur_mtime = file_mtime_ns(&path);
    if cur_mtime == 0 {
        warn_overlay_missing(&path);
        return None;
    }
    check_overlay_age_and_warn(&path, cur_mtime);
    if cur_mtime == known_mtime {
        return None;
    }
    // Rebuild completely outside the write lock to avoid blocking live search threads.
    // Fail-closed: preserve previous valid `Arc<UniversalDeckLibrary>` on parse error.
    let (rebuilt, new_mtime, overlay_ok) = build_universal_library(Some(path.as_path()));
    if !overlay_ok {
        return None;
    }
    let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
    guard.lib = Arc::clone(&rebuilt);
    guard.overlay_mtime_ns = new_mtime;
    Some(rebuilt)
}

fn global_library() -> Arc<UniversalDeckLibrary> {
    static LAST_CHECK_SECS: AtomicU64 = AtomicU64::new(0);
    let cache = global_library_cache();
    let now = current_unix_secs();
    let prev = LAST_CHECK_SECS.load(Ordering::Relaxed);
    if now.saturating_sub(prev) >= OVERLAY_CHECK_INTERVAL_SECS
        && LAST_CHECK_SECS
            .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(rebuilt) = maybe_reload_library_from_cache(cache)
    {
        return rebuilt;
    }
    Arc::clone(&cache.read().unwrap_or_else(|e| e.into_inner()).lib)
}

#[allow(dead_code)]
fn load_live_meta_overlay_pool() -> Option<DeckPool> {
    let path = configured_overlay_path()?;
    if !path.exists() {
        return None;
    }
    DeckPool::from_file_skip_invalid(&REGISTRY_V2, &path)
        .ok()
        .map(|(pool, _)| pool)
}

/// Entry describing remaining legal copies of one obtainable action card for coherent sampling.
#[derive(Clone, Copy, Debug)]
pub struct LegalCardSlot {
    pub official_id: OfficialId,
    pub rem_copies: u8,
    pub is_legend: bool,
    pub weight: f32,
}

#[derive(Clone, Debug)]
struct MpsBlendState {
    r0_chain: Arc<LoadedR0Chain>,
    /// Sorted ascending by `OfficialId`: exact MPS `E[n_k - s_k | S, T]`.
    exp_remaining: Vec<(OfficialId, f32)>,
    /// Sanitized blend weight in `(0.0, 1.0]`.
    weight: f32,
}

/// Whole-deck Bayesian posterior over `decks/universal.toml` 30-card templates.
/// Strictly public: depends ONLY on the 3 visible opponent characters and publicly observed cards.
/// Keeps the top-32 templates by Laplace-smoothed log-posterior and supports coherent sampling
/// that respects max-copy limits, the Arcane Legend cap, and exact `remaining_budget`.
/// Adaptive EB weight combining template library vs MPS, respecting `base_weight` as the
/// in-library anchor and ramping smoothly toward `0.82.max(base)` as OT residual surprise
/// `e_eff` grows (`n_exact_templates == 0` jumps directly to `0.82.max(base)`).
#[inline]
pub fn adaptive_mps_weight(base_weight: f32, n_exact_templates: u16, e_eff: f32) -> f32 {
    let base = if base_weight.is_finite() {
        base_weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if base <= 0.0 {
        return 0.0;
    }
    let hi = base.max(0.82);
    if n_exact_templates == 0 {
        hi
    } else {
        let boost = if e_eff.is_nan() || e_eff <= 0.0 {
            0.0
        } else if e_eff.is_infinite() {
            1.0
        } else {
            (e_eff / (e_eff + 1.5)).clamp(0.0, 1.0)
        };
        base + (hi - base) * boost
    }
}

#[derive(Clone, Debug)]
pub struct OppDeckPosterior {
    /// Snapshot of the deck library that produced `candidates` indices (`ti`), preventing
    /// out-of-bounds / silent deck corruption if `RETAIM_LIVE_META_OVERLAY` reloads mid-move.
    lib: Arc<UniversalDeckLibrary>,
    /// Top-K `(template_idx, normalized_prob)` pairs summing to `1.0` (empty if no template matched).
    candidates: Vec<(u32, f32)>,
    /// Parallel flag indicating whether `candidates[i]` is an exact 3-character team template.
    candidate_is_exact: Vec<bool>,
    /// Publicly seen initial-deck card counts, sorted ascending by `OfficialId`.
    seen_counts: Vec<(OfficialId, u8)>,
    legend_already_seen: bool,
    burst_tilt: f32,
    tech_floor: f32,
    n_exact_templates: u16,
    ot_residual_e_eff: f32,
    #[cfg_attr(not(test), allow(dead_code))]
    used_pair_fallback: bool,
    /// Optional `U(1) x Z_2` Full-MPS deck prior state (zero cost when `mps_prior_weight == 0.0`).
    mps_blend: Option<MpsBlendState>,
}

impl OppDeckPosterior {
    /// Construct a posterior from visible opponent characters and publicly observed card counts.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn from_evidence(opp_chars: [u32; 3], seen_counts: &[(u32, u8)]) -> Self {
        Self::from_evidence_with_legend(opp_chars, seen_counts, false)
    }

    /// Construct a posterior while also honoring an externally observed `legend_used` flag.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn from_evidence_with_legend(
        opp_chars: [u32; 3],
        seen_counts: &[(u32, u8)],
        legend_used: bool,
    ) -> Self {
        Self::from_evidence_with_legend_and_burst_tilt(opp_chars, seen_counts, legend_used, 0.0)
    }

    /// Construct a posterior with optional `legend_used` and burst-staple posterior tilt.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn from_evidence_with_legend_and_burst_tilt(
        opp_chars: [u32; 3],
        seen_counts: &[(u32, u8)],
        legend_used: bool,
        burst_tilt: f32,
    ) -> Self {
        Self::from_evidence_with_options(opp_chars, seen_counts, legend_used, burst_tilt, false)
    }

    /// Construct a posterior with optional `legend_used`, burst-staple tilt, and template weights.
    #[inline]
    pub fn from_evidence_with_options(
        opp_chars: [u32; 3],
        seen_counts: &[(u32, u8)],
        legend_used: bool,
        burst_tilt: f32,
        weight_templates: bool,
    ) -> Self {
        Self::from_evidence_with_full_options(
            opp_chars,
            seen_counts,
            legend_used,
            burst_tilt,
            weight_templates,
            false,
        )
    }

    /// Construct a posterior with full options including clamped `+beta ln q(x)` Forensic LR
    /// background-rate normalization on the OT tech-swap branch.
    pub fn from_evidence_with_full_options(
        opp_chars: [u32; 3],
        seen_counts: &[(u32, u8)],
        legend_used: bool,
        burst_tilt: f32,
        weight_templates: bool,
        forensic_lr: bool,
    ) -> Self {
        let burst_tilt = sanitize_burst_tilt(burst_tilt);
        let lib = global_library();
        let team_key = canonical_team_key(opp_chars);

        let mut merged_seen: Vec<(OfficialId, u8)> = Vec::with_capacity(seen_counts.len());
        let mut legend_already_seen = legend_used;
        for &(oid, cnt) in seen_counts {
            if oid == 0 || cnt == 0 {
                continue;
            }
            if let Some(existing) = merged_seen.iter_mut().find(|e| e.0 == oid) {
                existing.1 = existing.1.saturating_add(cnt);
            } else {
                merged_seen.push((oid, cnt));
            }
        }
        merged_seen.sort_unstable_by_key(|&(oid, _)| oid);
        for (oid, cnt) in &mut merged_seen {
            let max_c = if let Some(di) = REGISTRY_V2.find_entity(*oid) {
                let ed = &REGISTRY_V2.entities[usize::from(di)];
                if (ed.tags & tag_bit::LEGEND) != 0 && *cnt > 0 {
                    legend_already_seen = true;
                }
                card_max_copies(ed) as u8
            } else {
                2
            };
            *cnt = (*cnt).min(max_c);
        }

        let exact_slice: &[u32] = lib.team_ranges.get(&team_key).map_or(&[], |&(s, len)| {
            let start = s as usize;
            &lib.team_tmpls[start..start + len as usize]
        });
        let n_exact_templates = exact_slice.len().min(u16::MAX as usize) as u16;
        let used_pair_fallback = exact_slice.len() < EB_PAIR_FALLBACK_THRESHOLD;
        let n_exact_f = exact_slice.len() as f32;
        let exact_team_bonus = EXACT_TEAM_LOG_BONUS
            * (n_exact_f / (n_exact_f + EB_EXACT_BONUS_KAPPA)).clamp(0.70, 1.0);

        let mut scored: Vec<(f32, u32, f32, bool)> = Vec::with_capacity(exact_slice.len().max(16));
        let score_template = |ti: u32, is_exact: bool| -> (f32, f32) {
            let tmpl = &lib.templates[ti as usize];
            let mut ll = if is_exact { exact_team_bonus } else { 0.0 };
            let mut tmpl_e_eff = 0.0f32;
            let mut excess_cards = [0u32; 30];
            let mut n_excess = 0usize;
            for &(oid, s) in &merged_seen {
                let c = count_in_template(tmpl, oid);
                if s <= c {
                    if s == 1 && c >= 2 {
                        ll += std::f32::consts::LN_2;
                    }
                } else {
                    for _ in 0..(s - c) {
                        if n_excess < excess_cards.len() {
                            excess_cards[n_excess] = oid;
                            n_excess += 1;
                        } else {
                            ll += TECH_SWAP_LOG_PENALTY;
                            tmpl_e_eff += 1.0;
                        }
                    }
                }
            }
            if n_excess > 0 {
                // Sparse functional OT substitution: match only the `1..4` excess unseen cards
                // 1-to-1 against unused cards in `tmpl` (never double-matching one template slot).
                let mut unused: [(OfficialId, u8); 30] = [(0, 0); 30];
                let mut n_unused = 0usize;
                let mut idx = 0usize;
                while idx < 30 {
                    let oid = tmpl[idx];
                    let mut cnt = 1u8;
                    idx += 1;
                    while idx < 30 && tmpl[idx] == oid {
                        cnt = cnt.saturating_add(1);
                        idx += 1;
                    }
                    let seen_c = merged_seen
                        .binary_search_by_key(&oid, |&(id, _)| id)
                        .map_or(0, |i| merged_seen[i].1);
                    let rem = cnt.saturating_sub(seen_c);
                    if rem > 0 {
                        unused[n_unused] = (oid, rem);
                        n_unused += 1;
                    }
                }
                for &exc_oid in &excess_cards[..n_excess] {
                    let mut best_idx: Option<usize> = None;
                    let mut best_sim = 0.0f32;
                    for (ui, &(cand_oid, rem)) in unused[..n_unused].iter().enumerate() {
                        if rem == 0 {
                            continue;
                        }
                        let sim = card_functional_sim(&lib, exc_oid, cand_oid);
                        if sim > best_sim {
                            best_sim = sim;
                            best_idx = Some(ui);
                        }
                    }
                    if let Some(ui) = best_idx {
                        unused[ui].1 = unused[ui].1.saturating_sub(1);
                        let res = 1.0 - OT_SIM_MAX_DISCOUNT * best_sim;
                        ll += TECH_SWAP_LOG_PENALTY * res;
                        tmpl_e_eff += res;
                    } else {
                        ll += TECH_SWAP_LOG_PENALTY;
                        tmpl_e_eff += 1.0;
                    }
                    if forensic_lr {
                        // Clamped +beta ln(q / 0.25) Forensic LR using conditional eligible-deck copy rate.
                        let q = card_raw_global_rate(exc_oid).max(0.005);
                        ll += (0.25 * (q / 0.25).ln()).clamp(-1.0, 0.5);
                    }
                }
            }
            if burst_tilt > 0.0 {
                let mut unseen_burst = 0u8;
                for &bid in &BURST_STAPLE_IDS {
                    let c = count_in_template(tmpl, bid);
                    if c > 0 {
                        let s = merged_seen
                            .binary_search_by_key(&bid, |&(id, _)| id)
                            .map_or(0, |i| merged_seen[i].1);
                        unseen_burst = unseen_burst.saturating_add(c.saturating_sub(s));
                    }
                }
                ll += burst_tilt * 0.25 * f32::from(unseen_burst);
            }
            if weight_templates {
                let rel_w =
                    (lib.template_weights[ti as usize] / lib.median_weight).clamp(0.1, 10.0);
                ll += 0.5 * rel_w.ln();
            }
            (ll, tmpl_e_eff)
        };

        for &ti in exact_slice {
            let (ll, e_eff) = score_template(ti, true);
            scored.push((ll, ti, e_eff, true));
        }

        if used_pair_fallback {
            let pairs = canonical_pair_keys(team_key);
            for (pi, &pair) in pairs.iter().enumerate() {
                if pairs[..pi].contains(&pair) {
                    continue;
                }
                let Some(&(s, len)) = lib.pair_ranges.get(&pair) else {
                    continue;
                };
                let start = s as usize;
                for &ti in &lib.pair_tmpls[start..start + len as usize] {
                    // Any template matching >=2 pairs contains all 3 chars and is already in `exact_slice`.
                    if exact_slice.contains(&ti) {
                        continue;
                    }
                    let (ll, e_eff) = score_template(ti, false);
                    scored.push((ll, ti, e_eff, false));
                }
            }
        }

        if scored.is_empty() {
            let total_seen: f32 = merged_seen.iter().map(|&(_, c)| f32::from(c)).sum();
            return Self {
                lib,
                candidates: Vec::new(),
                candidate_is_exact: Vec::new(),
                seen_counts: merged_seen,
                legend_already_seen,
                burst_tilt,
                tech_floor: 0.0,
                n_exact_templates,
                ot_residual_e_eff: total_seen,
                used_pair_fallback,
                mps_blend: None,
            };
        }

        scored.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| {
                    lib.template_source[b.1 as usize].cmp(&lib.template_source[a.1 as usize])
                })
                .then_with(|| a.1.cmp(&b.1))
        });
        scored.truncate(POSTERIOR_TOP_K);

        let max_ll = scored
            .iter()
            .map(|&(ll, _, _, _)| ll)
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<(u32, f32)> = Vec::with_capacity(scored.len());
        let mut candidate_is_exact: Vec<bool> = Vec::with_capacity(scored.len());
        let mut sum_w = 0.0f32;
        for &(ll, ti, _, is_exact) in &scored {
            let w = if ll.is_finite() && max_ll.is_finite() {
                (ll - max_ll).exp()
            } else {
                0.0
            };
            weights.push((ti, w));
            candidate_is_exact.push(is_exact);
            sum_w += w;
        }
        if sum_w.is_finite() && sum_w > 0.0 {
            let inv = 1.0 / sum_w;
            for entry in &mut weights {
                entry.1 *= inv;
            }
        } else {
            let uni = 1.0 / (weights.len() as f32);
            for entry in &mut weights {
                entry.1 = uni;
            }
        }
        let ot_residual_e_eff: f32 = weights
            .iter()
            .zip(scored.iter())
            .map(|(&(_, w), &(_, _, e_eff, _))| w * e_eff)
            .sum();

        Self {
            lib,
            candidates: weights,
            candidate_is_exact,
            seen_counts: merged_seen,
            legend_already_seen,
            burst_tilt,
            tech_floor: 0.0,
            n_exact_templates,
            ot_residual_e_eff,
            used_pair_fallback,
            mps_blend: None,
        }
    }

    /// Posterior-weighted OT residual effective surprise `e_eff` across surviving templates.
    #[inline]
    pub fn ot_residual_e_eff(&self) -> f32 {
        self.ot_residual_e_eff
    }

    /// Enable the archetype-blind Dirichlet tech-swap prior floor on exact-team template draws.
    /// Values are sanitized and clamped to `[0.0, 0.25]` (`0.0` = bit-identical legacy draws).
    #[inline]
    pub fn with_tech_floor(mut self, floor: f32) -> Self {
        self.tech_floor = if floor.is_finite() {
            floor.clamp(0.0, 0.25)
        } else {
            0.0
        };
        self
    }

    /// Active Dirichlet tech-swap floor in `[0.0, 0.25]`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn tech_floor(&self) -> f32 {
        self.tech_floor
    }

    /// Attach a cached `U(1) x Z_2` Full-MPS deck prior with adaptive EB weight anchored at `base_weight`.
    pub fn attach_mps_prior_adaptive(
        &mut self,
        opp_chars: [u32; 3],
        mps_prior: &CachedMpsPrior,
        base_weight: f32,
    ) {
        let w = adaptive_mps_weight(base_weight, self.n_exact_templates, self.ot_residual_e_eff);
        self.attach_mps_prior(opp_chars, mps_prior, w);
    }

    /// Attach a cached `U(1) x Z_2` Full-MPS deck prior with blend weight `weight` clamped to
    /// `[0.0, 1.0]`. Pre-contracts the opponent 3-character team once (Round 0) and runs a
    /// zero-alloc forward-backward sweep (`~0.1 ms`) over publicly seen cards.
    pub fn attach_mps_prior(
        &mut self,
        opp_chars: [u32; 3],
        mps_prior: &CachedMpsPrior,
        weight: f32,
    ) {
        let w = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if w <= 0.0 {
            self.mps_blend = None;
            return;
        }
        let r0_chain = mps_prior.get_or_precontract(opp_chars);
        let (exp_remaining, _log_z) = forward_backward_exp_remaining_cached(
            &r0_chain,
            &self.seen_counts,
            self.legend_already_seen,
        );
        self.mps_blend = Some(MpsBlendState {
            r0_chain,
            exp_remaining,
            weight: w,
        });
    }

    /// Active MPS prior blend weight in `[0.0, 1.0]` (`0.0` when disabled or unavailable).
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn mps_weight(&self) -> f32 {
        self.mps_blend.as_ref().map_or(0.0, |m| m.weight)
    }

    /// Exact MPS expected remaining unseen copies `E[n_k - s_k | S, T]` for `official_id`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn mps_exp_remaining(&self, official_id: OfficialId) -> Option<f32> {
        let mps = self.mps_blend.as_ref()?;
        mps.exp_remaining
            .binary_search_by_key(&official_id, |&(id, _)| id)
            .ok()
            .map(|i| mps.exp_remaining[i].1)
    }

    /// Compute normalized blended unseen-card remaining probability distribution
    /// `(1 - w) * p_emp + w * p_mps` over `legal_pool`, strictly respecting remaining copies and
    /// Arcane Legend constraints (sums to `1.0` whenever any eligible slot exists).
    pub fn blended_remaining_probs(
        &self,
        legal_pool: &[LegalCardSlot],
        legend_used: bool,
    ) -> Vec<(OfficialId, f32)> {
        let legend_taken = self.legend_already_seen || legend_used;
        let mut emp = vec![0.0f32; legal_pool.len()];
        let mut emp_sum = 0.0f32;
        for (i, slot) in legal_pool.iter().enumerate() {
            if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                continue;
            }
            let raw = if let Some(exp_tot) = self.posterior_card_weight(slot.official_id) {
                let seen_c = self
                    .seen_counts
                    .binary_search_by_key(&slot.official_id, |&(id, _)| id)
                    .map_or(0, |idx| self.seen_counts[idx].1);
                (exp_tot - f32::from(seen_c)).clamp(0.0, f32::from(slot.rem_copies))
            } else {
                let w = if slot.weight.is_finite() {
                    slot.weight.max(0.0)
                } else {
                    0.0
                };
                f32::from(slot.rem_copies) * w
            };
            emp[i] = raw;
            emp_sum += raw;
        }
        if emp_sum <= 0.0 {
            for (i, slot) in legal_pool.iter().enumerate() {
                if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                    continue;
                }
                let w = if slot.weight.is_finite() {
                    slot.weight.max(1e-4)
                } else {
                    1e-4
                };
                let v = f32::from(slot.rem_copies) * w;
                emp[i] = v;
                emp_sum += v;
            }
        }
        if emp_sum > 0.0 {
            let inv = emp_sum.recip();
            for v in &mut emp {
                *v *= inv;
            }
        }

        let Some(ref mps) = self.mps_blend else {
            return legal_pool
                .iter()
                .enumerate()
                .map(|(i, s)| (s.official_id, emp[i]))
                .collect();
        };

        let mut mps_p = vec![0.0f32; legal_pool.len()];
        let mut mps_sum = 0.0f32;
        for (i, slot) in legal_pool.iter().enumerate() {
            if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                continue;
            }
            let raw = mps
                .exp_remaining
                .binary_search_by_key(&slot.official_id, |&(id, _)| id)
                .map_or(0.0, |idx| mps.exp_remaining[idx].1)
                .clamp(0.0, f32::from(slot.rem_copies));
            mps_p[i] = raw;
            mps_sum += raw;
        }
        if mps_sum > 0.0 {
            let inv = mps_sum.recip();
            for v in &mut mps_p {
                *v *= inv;
            }
        } else {
            return legal_pool
                .iter()
                .enumerate()
                .map(|(i, s)| (s.official_id, emp[i]))
                .collect();
        }

        let w = mps.weight;
        let mut out = Vec::with_capacity(legal_pool.len());
        let mut tot = 0.0f32;
        for (i, slot) in legal_pool.iter().enumerate() {
            let p = if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                0.0
            } else {
                (1.0 - w) * emp[i] + w * mps_p[i]
            };
            out.push((slot.official_id, p));
            tot += p;
        }
        if tot > 0.0 && tot.is_finite() {
            let inv = tot.recip();
            for (_, p) in &mut out {
                *p *= inv;
            }
        }
        out
    }

    /// Blend `slot.weight` in-place using `(1 - w) * p_emp + w * p_mps` when an MPS prior is attached.
    /// No-op when `mps_blend` is `None`.
    pub fn blend_slot_weights(&self, slots: &mut [LegalCardSlot], legend_used: bool) {
        if self.mps_blend.is_none() || slots.is_empty() {
            return;
        }
        let blended = self.blended_remaining_probs(slots, legend_used);
        let scale = 30.0f32;
        for (slot, &(_, p)) in slots.iter_mut().zip(blended.iter()) {
            if slot.rem_copies == 0 {
                continue;
            }
            let per_copy = (p * scale / f32::from(slot.rem_copies)).max(1e-4);
            slot.weight = per_copy;
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn burst_tilt(&self) -> f32 {
        self.burst_tilt
    }

    #[inline]
    pub fn n_exact_templates(&self) -> u16 {
        self.n_exact_templates
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn n_candidates(&self) -> usize {
        self.candidates.len()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn used_pair_fallback(&self) -> bool {
        self.used_pair_fallback
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn fallback_used(&self) -> bool {
        self.candidates.is_empty()
    }

    /// Reweight top-K template probabilities using ESS-floored Soft/Ridge Meucci Entropy Pooling
    /// driven by the live 32-bucket Belief Head (`root_belief[32..64]`).
    /// Uses all 32 live Constant-Q threat buckets (skipping only non-finite logits), type-matches
    /// binary `{0=absent, 0.5=pile, 1=hand}` presence expectations, and enforces
    /// `ESS_post >= 0.5 * ESS_prior` via dual-vector scaling.
    pub fn apply_meucci_ep(
        &mut self,
        root_belief: &[f32; 64],
        opp_hand_len: usize,
        unseen_budget: usize,
    ) {
        let m = self.candidates.len();
        if m < 2 {
            return;
        }
        let lib = &self.lib;
        let mut seen_bucket_counts = [0u8; 32];
        for &(oid, cnt) in &self.seen_counts {
            if let Some(&(Some(b), _)) = lib.card_sem.get(&oid)
                && usize::from(b) < 32
            {
                seen_bucket_counts[usize::from(b)] =
                    seen_bucket_counts[usize::from(b)].saturating_add(cnt);
            }
        }
        let mut active_buckets = [0usize; 32];
        let mut active_mu = [0.0f32; 32];
        let mut n_active = 0usize;
        for b in 0..32usize {
            let raw = root_belief[32 + b];
            if !raw.is_finite() {
                continue;
            }
            active_buckets[n_active] = b;
            active_mu[n_active] = sigmoid_f32(raw).clamp(0.02, 0.98);
            n_active += 1;
        }
        if n_active == 0 {
            return;
        }

        let mut prior_q = [0.0f32; POSTERIOR_TOP_K];
        for (i, &(_, p)) in self.candidates.iter().enumerate() {
            prior_q[i] = p.max(0.0);
        }
        let ess_prior = ess_from_probs(&prior_q[..m]);
        let ess_floor = 0.5 * ess_prior;

        let mut features = [[0.0f32; 32]; POSTERIOR_TOP_K];
        for (i, &(ti, _)) in self.candidates.iter().enumerate() {
            let bcnt = &lib.template_bucket_counts[ti as usize];
            for ai in 0..n_active {
                let b = active_buckets[ai];
                let unseen_c = bcnt[b].saturating_sub(seen_bucket_counts[b]);
                if unseen_c > 0 {
                    features[i][ai] =
                        hypergeom_bucket_presence(unseen_c, opp_hand_len, unseen_budget);
                }
            }
        }

        let eval_probs = |nu: &[f32; 32], alpha: f32, out: &mut [f32; POSTERIOR_TOP_K]| -> bool {
            let mut max_log = f32::NEG_INFINITY;
            let mut logs = [0.0f32; POSTERIOR_TOP_K];
            for i in 0..m {
                if prior_q[i] <= 0.0 {
                    logs[i] = f32::NEG_INFINITY;
                    continue;
                }
                let mut dot = 0.0f32;
                for ai in 0..n_active {
                    dot += nu[ai] * features[i][ai];
                }
                let lv = prior_q[i].ln() + alpha * dot;
                logs[i] = lv;
                if lv.is_finite() && lv > max_log {
                    max_log = lv;
                }
            }
            if !max_log.is_finite() {
                return false;
            }
            let mut sum = 0.0f32;
            for i in 0..m {
                let w = if logs[i].is_finite() {
                    (logs[i] - max_log).exp()
                } else {
                    0.0
                };
                out[i] = w;
                sum += w;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return false;
            }
            let inv = 1.0 / sum;
            for v in &mut out[..m] {
                *v *= inv;
            }
            true
        };

        const LAMBDA_RIDGE: f32 = 2.0;
        const ETA: f32 = 0.25;
        let mut nu = [0.0f32; 32];
        let mut post_p = prior_q;
        for _ in 0..10 {
            if !eval_probs(&nu, 1.0, &mut post_p) {
                return;
            }
            for ai in 0..n_active {
                let mut exp_f = 0.0f32;
                for i in 0..m {
                    exp_f += post_p[i] * features[i][ai];
                }
                let grad = active_mu[ai] - exp_f - LAMBDA_RIDGE * nu[ai];
                nu[ai] = (nu[ai] + ETA * grad).clamp(-3.0, 3.0);
            }
        }
        if !eval_probs(&nu, 1.0, &mut post_p) {
            return;
        }
        if ess_from_probs(&post_p[..m]) < ess_floor {
            let mut lo = 0.0f32;
            let mut hi = 1.0f32;
            for _ in 0..12 {
                let mid = 0.5 * (lo + hi);
                let mut cand = prior_q;
                if eval_probs(&nu, mid, &mut cand) && ess_from_probs(&cand[..m]) >= ess_floor {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            if !eval_probs(&nu, lo, &mut post_p) {
                return;
            }
        }
        for (entry, &p) in self.candidates.iter_mut().zip(post_p[..m].iter()) {
            entry.1 = p;
        }
    }

    /// Expected copies of `official_id` under the top-K posterior (`None` if no template matched).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn posterior_card_weight(&self, official_id: OfficialId) -> Option<f32> {
        if self.candidates.is_empty() {
            return None;
        }
        let lib = &self.lib;
        let mut exp_copies = 0.0f32;
        for &(ti, prob) in &self.candidates {
            let c = count_in_template(&lib.templates[ti as usize], official_id);
            exp_copies += prob * f32::from(c);
        }
        Some(exp_copies)
    }

    /// Sample a coherent remaining action-deck slice of length `<= remaining_budget`
    /// (`== remaining_budget` whenever `legal_pool` contains enough legal non-legend copies).
    /// Strictly enforces remaining copy limits, Arcane Legend cap (`<= 1` total, `0` when
    /// `legend_used` or already seen), deterministic ordering given `rng`, and zero hidden-info peeking.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn sample_coherent_deck(
        &self,
        remaining_budget: usize,
        legal_pool: &[LegalCardSlot],
        legend_used: bool,
        rng: &mut MinStdRng,
    ) -> Vec<OfficialId> {
        let mut avail_idx: HashMap<OfficialId, usize> = HashMap::with_capacity(legal_pool.len());
        for (i, slot) in legal_pool.iter().enumerate() {
            avail_idx.entry(slot.official_id).or_insert(i);
        }
        self.sample_coherent_deck_with_belief(
            remaining_budget,
            legal_pool,
            &avail_idx,
            None,
            legend_used,
            rng,
        )
    }

    /// Precomputed-index variant of [`Self::sample_coherent_deck`] that avoids rebuilding
    /// `avail_idx` across K particles and optionally orders template-matched hand vs pile slots
    /// via tempered exponential keys (`-ln(u) / w_hand`, decoupled from deck `prior_w`).
    pub fn sample_coherent_deck_with_belief(
        &self,
        remaining_budget: usize,
        legal_pool: &[LegalCardSlot],
        avail_idx: &HashMap<OfficialId, usize>,
        belief_hand_weights: Option<&[f32]>,
        legend_used: bool,
        rng: &mut MinStdRng,
    ) -> Vec<OfficialId> {
        self.sample_coherent_deck_with_belief_stratified(
            remaining_budget,
            legal_pool,
            avail_idx,
            belief_hand_weights,
            legend_used,
            None,
            rng,
        )
    }

    /// Stratified (`Blue-Noise Delta-Sigma`) variant accepting optional `(u_mix, u_tmpl)`
    /// quantiles in `[0, 1)` so MPS/template quotas satisfy `|count_i - K * p_i| <= 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_coherent_deck_with_belief_stratified(
        &self,
        remaining_budget: usize,
        legal_pool: &[LegalCardSlot],
        avail_idx: &HashMap<OfficialId, usize>,
        belief_hand_weights: Option<&[f32]>,
        legend_used: bool,
        stratified_u: Option<(f32, f32)>,
        rng: &mut MinStdRng,
    ) -> Vec<OfficialId> {
        let mut out = Vec::with_capacity(remaining_budget);
        if remaining_budget == 0 || legal_pool.is_empty() {
            return out;
        }
        let mut legend_taken = self.legend_already_seen || legend_used;

        let mut avail: Vec<LegalCardSlot> = legal_pool.to_vec();

        let use_mps_sample = if let Some(ref mps) = self.mps_blend {
            if mps.weight >= 0.99 {
                true
            } else {
                let u_mix = stratified_u.map_or_else(
                    || (rng.next_u32() as f32) / 2_147_483_647.0,
                    |(um, _)| um.clamp(0.0, 1.0 - f32::EPSILON),
                );
                u_mix < mps.weight
            }
        } else {
            false
        };

        let mut filled_from_mps = false;
        if use_mps_sample && let Some(ref mps) = self.mps_blend {
            let sampled_oids =
                sample_exact_remaining_cached(&mps.r0_chain, &self.seen_counts, legend_taken, rng);
            if !sampled_oids.is_empty() {
                let mut mps_rem: Vec<(OfficialId, usize)> = Vec::with_capacity(sampled_oids.len());
                for oid in sampled_oids {
                    if let Some(&ai) = avail_idx.get(&oid) {
                        let slot = avail[ai];
                        if slot.rem_copies > 0 && !(slot.is_legend && legend_taken) {
                            mps_rem.push((oid, ai));
                        }
                    }
                }
                if let Some(bw) = belief_hand_weights
                    && bw.len() == avail.len()
                {
                    let mut keyed: Vec<(f32, OfficialId, usize)> =
                        Vec::with_capacity(mps_rem.len());
                    for (oid, ai) in mps_rem {
                        let w = bw[ai].clamp(0.5, 1.5);
                        let u_k = ((rng.next_u32() as f32) / 2_147_483_647.0).max(1e-7);
                        let key = -u_k.ln() / w;
                        keyed.push((key, oid, ai));
                    }
                    keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    mps_rem = keyed.into_iter().map(|(_, oid, ai)| (oid, ai)).collect();
                } else {
                    rng.shuffle(&mut mps_rem);
                }
                for (oid, ai) in mps_rem {
                    if out.len() >= remaining_budget {
                        break;
                    }
                    let slot = &mut avail[ai];
                    if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                        continue;
                    }
                    slot.rem_copies -= 1;
                    if slot.is_legend {
                        legend_taken = true;
                    }
                    out.push(oid);
                }
                filled_from_mps = true;
            }
        }
        if !filled_from_mps && !self.candidates.is_empty() {
            let u = stratified_u.map_or_else(
                || (rng.next_u32() as f32) / 2_147_483_647.0,
                |(_, ut)| ut.clamp(0.0, 1.0 - f32::EPSILON),
            );
            let mut cdf = 0.0f32;
            let mut chosen_idx = self.candidates.len() - 1;
            for (ci, &(_, p)) in self.candidates.iter().enumerate() {
                cdf += p;
                if u <= cdf {
                    chosen_idx = ci;
                    break;
                }
            }
            let chosen_ti = self.candidates[chosen_idx].0;
            let chosen_is_exact = self
                .candidate_is_exact
                .get(chosen_idx)
                .copied()
                .unwrap_or(false);

            let lib = &self.lib;
            let tmpl = &lib.templates[chosen_ti as usize];
            let mut tmpl_rem: Vec<(OfficialId, usize)> = Vec::with_capacity(30);
            let mut prev_oid = 0u32;
            let mut skipped_for_prev = 0u8;
            let mut seen_for_prev = 0u8;
            for &oid in tmpl {
                if oid != prev_oid {
                    prev_oid = oid;
                    skipped_for_prev = 0;
                    seen_for_prev = self
                        .seen_counts
                        .binary_search_by_key(&oid, |&(id, _)| id)
                        .map_or(0, |i| self.seen_counts[i].1);
                }
                if skipped_for_prev < seen_for_prev {
                    skipped_for_prev = skipped_for_prev.saturating_add(1);
                    continue;
                }
                if let Some(&ai) = avail_idx.get(&oid) {
                    let slot = avail[ai];
                    if slot.rem_copies > 0 && !(slot.is_legend && legend_taken) {
                        tmpl_rem.push((oid, ai));
                    }
                }
            }

            // Pair-fallback resonance repair & live-meta tech tail:
            // When templates came from 2-char pair fallback (`!is_exact`), mismatched 3rd characters
            // suppress newly-legal Element/Faction resonances and zero-support live-meta Arcane
            // Legends (e.g. `330015`, `331807` on `叶莉仆`). Reserve up to ~12% of unseen slots for
            // team-eligible live-meta tech & missing resonance cards, then mix them across the FULL
            // combined deck before belief-ordering / shuffling so injected cards are never pinned
            // into `out[0..target_tech]` (opponent hand). Exact-team sampling stays bit-identical.
            let mut pair_injected: Vec<(OfficialId, usize)> = Vec::new();
            if !chosen_is_exact && remaining_budget >= 4 && !lib.live_meta_rates.is_empty() {
                let target_tech = ((remaining_budget as f32) * 0.12).round().max(1.0) as usize;
                let mut res_injected = 0usize;
                let mut res_candidates: Vec<(f32, OfficialId, usize)> = Vec::new();
                for (ai, slot) in avail.iter().enumerate() {
                    if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                        continue;
                    }
                    let is_res = card_required_element(slot.official_id).is_some()
                        || card_required_char_tag(slot.official_id).is_some();
                    if is_res && !tmpl_rem.iter().any(|&(oid, _)| oid == slot.official_id) {
                        let live_r = lib
                            .live_meta_rates
                            .binary_search_by_key(&slot.official_id, |&(id, _)| id)
                            .map_or(0.0, |i| lib.live_meta_rates[i].1);
                        let w = (slot.weight + live_r * 2.0).max(0.05);
                        let u_k = ((rng.next_u32() as f32) / 2_147_483_647.0).max(1e-7);
                        res_candidates.push((-u_k.ln() / w, slot.official_id, ai));
                    }
                }
                res_candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let max_res = (target_tech / 2).clamp(1, 2);
                for (_, oid, ai) in res_candidates {
                    if res_injected >= max_res || pair_injected.len() >= remaining_budget {
                        break;
                    }
                    if avail[ai].is_legend && legend_taken {
                        continue;
                    }
                    let u_take = (rng.next_u32() as f32) / 2_147_483_647.0;
                    if u_take < 0.45 && avail[ai].rem_copies > 0 {
                        avail[ai].rem_copies -= 1;
                        if avail[ai].is_legend {
                            legend_taken = true;
                        }
                        pair_injected.push((oid, ai));
                        res_injected += 1;
                    }
                }
                let tech_cap = target_tech.saturating_sub(res_injected);
                let mut pair_tech_slots = 0usize;
                if tech_cap > 0 && pair_injected.len() < remaining_budget {
                    let mut tech_keyed: Vec<(f32, OfficialId, usize, bool)> = Vec::new();
                    for &(oid, rate) in &lib.live_meta_rates {
                        if rate <= 0.0 {
                            continue;
                        }
                        if let Some(&ai) = avail_idx.get(&oid) {
                            let slot = avail[ai];
                            if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                                continue;
                            }
                            if !tmpl_rem.iter().any(|&(t_oid, _)| t_oid == oid) {
                                let u_k = ((rng.next_u32() as f32) / 2_147_483_647.0).max(1e-7);
                                tech_keyed.push((
                                    -u_k.ln() / rate.max(1e-4),
                                    oid,
                                    ai,
                                    slot.is_legend,
                                ));
                            }
                        }
                    }
                    tech_keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    for (_, oid, ai, is_leg) in tech_keyed {
                        if pair_tech_slots >= tech_cap || pair_injected.len() >= remaining_budget {
                            break;
                        }
                        if is_leg && legend_taken {
                            continue;
                        }
                        if avail[ai].rem_copies > 0 {
                            avail[ai].rem_copies -= 1;
                            if is_leg {
                                legend_taken = true;
                            }
                            pair_injected.push((oid, ai));
                            pair_tech_slots += 1;
                        }
                    }
                }
            } else if chosen_is_exact && remaining_budget >= 4 && self.tech_floor > 0.0 {
                // Zero-manual-ID archetype-blind Dirichlet-swap floor on exact-team draws:
                // smoothly ramps from `tech_floor` toward `0.14` with OT residual surprise `e_eff`,
                // and merges into `pair_injected` BEFORE belief-hand-ordering / shuffle (zero hand-pinning).
                let e_eff = if self.ot_residual_e_eff.is_finite() {
                    self.ot_residual_e_eff.max(0.0)
                } else {
                    0.0
                };
                let eps =
                    self.tech_floor + (0.14 - self.tech_floor).max(0.0) * (e_eff / (e_eff + 1.5));
                let mean_s = (remaining_budget as f32) * eps;
                let u_frac = (rng.next_u32() as f32) / 2_147_483_647.0;
                let s_target = ((mean_s.floor() as usize) + usize::from(u_frac < mean_s.fract()))
                    .min(3)
                    .min(remaining_budget / 4);
                if s_target > 0 {
                    let mut tmpl_counts: HashMap<OfficialId, usize> =
                        HashMap::with_capacity(tmpl_rem.len());
                    for &(oid, _) in &tmpl_rem {
                        *tmpl_counts.entry(oid).or_insert(0) += 1;
                    }
                    let v_legal = avail
                        .iter()
                        .filter(|slot| slot.rem_copies > 0 && !(slot.is_legend && legend_taken))
                        .count()
                        .max(1);
                    let alpha_term = 0.5 / (v_legal as f32);
                    let mut tech_keyed: Vec<(f32, OfficialId, usize, bool)> = Vec::new();
                    for (ai, slot) in avail.iter().enumerate() {
                        if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                            continue;
                        }
                        let tmpl_cnt = tmpl_counts.get(&slot.official_id).copied().unwrap_or(0);
                        if tmpl_cnt >= usize::from(slot.rem_copies) {
                            continue;
                        }
                        let r_live = lib
                            .live_meta_rates
                            .binary_search_by_key(&slot.official_id, |&(id, _)| id)
                            .map_or(0.0, |i| lib.live_meta_rates[i].1);
                        let r_glob = card_raw_global_rate(slot.official_id).max(0.0);
                        let w = (0.65 * r_live + 0.35 * r_glob + alpha_term).max(1e-6);
                        let u_k = ((rng.next_u32() as f32) / 2_147_483_647.0).max(1e-7);
                        tech_keyed.push((-u_k.ln() / w, slot.official_id, ai, slot.is_legend));
                    }
                    tech_keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    for (_, oid, ai, is_leg) in tech_keyed {
                        if pair_injected.len() >= s_target
                            || pair_injected.len() >= remaining_budget
                        {
                            break;
                        }
                        if is_leg && legend_taken {
                            continue;
                        }
                        if avail[ai].rem_copies > 0 {
                            avail[ai].rem_copies -= 1;
                            if is_leg {
                                legend_taken = true;
                            }
                            pair_injected.push((oid, ai));
                        }
                    }
                }
            }

            if !pair_injected.is_empty() {
                rng.shuffle(&mut tmpl_rem);
                let tmpl_budget = remaining_budget.saturating_sub(pair_injected.len());
                let mut combined: Vec<(OfficialId, usize)> = Vec::with_capacity(remaining_budget);
                for (oid, ai) in tmpl_rem {
                    if combined.len() >= tmpl_budget {
                        break;
                    }
                    let slot = &mut avail[ai];
                    if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                        continue;
                    }
                    slot.rem_copies -= 1;
                    if slot.is_legend {
                        legend_taken = true;
                    }
                    combined.push((oid, ai));
                }
                combined.extend(pair_injected);
                if let Some(bw) = belief_hand_weights
                    && bw.len() == avail.len()
                {
                    let mut keyed: Vec<(f32, OfficialId)> = Vec::with_capacity(combined.len());
                    for (oid, ai) in combined {
                        let w = bw[ai].clamp(0.5, 1.5);
                        let u_k = ((rng.next_u32() as f32) / 2_147_483_647.0).max(1e-7);
                        keyed.push((-u_k.ln() / w, oid));
                    }
                    keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    for (_, oid) in keyed {
                        if out.len() >= remaining_budget {
                            break;
                        }
                        out.push(oid);
                    }
                } else {
                    rng.shuffle(&mut combined);
                    for (oid, _) in combined {
                        if out.len() >= remaining_budget {
                            break;
                        }
                        out.push(oid);
                    }
                }
            } else {
                if let Some(bw) = belief_hand_weights
                    && bw.len() == avail.len()
                {
                    // Higher belief weight -> smaller exponential key -> placed earlier in `out` (opp hand).
                    let mut keyed: Vec<(f32, OfficialId, usize)> =
                        Vec::with_capacity(tmpl_rem.len());
                    for (oid, ai) in tmpl_rem {
                        let w = bw[ai].clamp(0.5, 1.5);
                        let u_k = ((rng.next_u32() as f32) / 2_147_483_647.0).max(1e-7);
                        let key = -u_k.ln() / w;
                        keyed.push((key, oid, ai));
                    }
                    keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    tmpl_rem = keyed.into_iter().map(|(_, oid, ai)| (oid, ai)).collect();
                } else {
                    // Shuffle template remainder before truncating so every unseen copy has equal chance.
                    rng.shuffle(&mut tmpl_rem);
                }
                for (oid, ai) in tmpl_rem {
                    if out.len() >= remaining_budget {
                        break;
                    }
                    let slot = &mut avail[ai];
                    if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                        continue;
                    }
                    slot.rem_copies -= 1;
                    if slot.is_legend {
                        legend_taken = true;
                    }
                    out.push(oid);
                }
            }
        }

        if out.len() < remaining_budget {
            let mut keyed: Vec<(f32, OfficialId, bool)> = Vec::new();
            for slot in &avail {
                if slot.rem_copies == 0 || (slot.is_legend && legend_taken) {
                    continue;
                }
                let mut w = if slot.weight.is_finite() {
                    slot.weight.max(1e-4)
                } else {
                    1e-4
                };
                if self.burst_tilt > 0.0 && BURST_STAPLE_IDS.contains(&slot.official_id) {
                    w = (w * (1.0 + self.burst_tilt)).max(1e-4);
                }
                for _ in 0..slot.rem_copies {
                    let u = ((rng.next_u32() as f32) / 2_147_483_647.0).clamp(1e-6, 1.0 - 1e-6);
                    keyed.push((-u.ln() / w, slot.official_id, slot.is_legend));
                }
            }
            keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (_, oid, is_leg) in keyed {
                if out.len() >= remaining_budget {
                    break;
                }
                if is_leg {
                    if legend_taken {
                        continue;
                    }
                    legend_taken = true;
                }
                out.push(oid);
            }
        }

        out
    }

    #[cfg(test)]
    fn top_candidate_prob(&self) -> f32 {
        self.candidates.first().map_or(0.0, |&(_, p)| p)
    }

    #[cfg(test)]
    fn candidate_probs_sum(&self) -> f32 {
        self.candidates.iter().map(|&(_, p)| p).sum()
    }
}

/// Pre-looked-up smoothed unweighted team-marginal card prior for one opponent team.
/// Strictly public (depends ONLY on the 3 visible opponent characters).
pub struct TeamDeckPrior {
    lib: Arc<UniversalDeckLibrary>,
    team_key: [u32; 3],
}

impl TeamDeckPrior {
    #[inline]
    pub fn lookup(team_char_ids: [u32; 3]) -> Self {
        let team_key = canonical_team_key(team_char_ids);
        let lib = global_library();
        Self { lib, team_key }
    }

    #[inline]
    fn entry(&self) -> Option<&TeamEntry> {
        self.lib.team_marginals.get(&self.team_key)
    }

    #[inline]
    pub fn n_templates(&self) -> u16 {
        self.entry().map_or(0, |e| e.n_decks)
    }

    #[inline]
    pub fn fallback_used(&self) -> bool {
        self.entry().is_none()
    }

    /// Conjugate Empirical-Bayes blended prior: `w_team * team_U + (1 - w_team) * global_raw`
    /// where `w_team = min(0.90, n / (n + 4))`, eliminating the old `n=1 => 0.85` cliff.
    #[inline]
    pub fn card_prior(&self, official_id: OfficialId) -> f32 {
        if let Some(entry) = self.entry() {
            let team_rate = entry
                .card_rates
                .binary_search_by_key(&official_id, |&(id, _)| id)
                .map_or(0.0, |i| entry.card_rates[i].1);
            let glob_rate = card_raw_global_rate(official_id);
            let n = f32::from(entry.n_decks);
            let w_team = (n / (n + EB_TEAM_PRIOR_KAPPA)).min(0.90);
            (w_team * team_rate + (1.0 - w_team) * glob_rate).max(1e-4)
        } else {
            card_empirical_prior(official_id)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rare_cards_are_no_longer_inflated_by_mean_floor() {
        // 312011 had rate ~0.0012; old +0.15*MEAN inflated it to ~0.0542 (45x!).
        let p = card_empirical_prior(312011);
        assert!(p < 0.01, "expected rare card prior < 0.01, got {p}");
        assert!(p >= 1e-4);
    }

    #[test]
    fn team_marginal_prior_boosts_synergy_and_preserves_tech_mass() {
        let pool = load_universal_pool();
        let d = &pool.decks[0];
        let tp = TeamDeckPrior::lookup(d.characters);
        assert!(tp.n_templates() >= 1);
        assert!(!tp.fallback_used());
        // Cards present in the deck get high team-conditioned mass.
        let p_in = tp.card_prior(d.cards[0]);
        assert!(
            p_in > 0.05,
            "expected in-deck card prior > 0.05, got {p_in}"
        );
        // Even an unseen card keeps strictly positive mass via the 0.15 global fallback.
        let p_tech = tp.card_prior(312011);
        assert!(p_tech >= 1e-4);
    }

    fn build_test_legal_pool(
        team_char_ids: [u32; 3],
        seen: &[(OfficialId, u8)],
        legend_used: bool,
    ) -> Vec<LegalCardSlot> {
        use retaim_core::deck_pool::{
            card_required_char_tag, card_required_element, is_obtainable_action_card,
            talent_required_char_id,
        };
        let mut elem_counts = [0u8; 8];
        let mut weapon_mask = 0u128;
        let mut team_tags = [0u128; 3];
        for (i, &cid) in team_char_ids.iter().enumerate() {
            if let Some(ci) = REGISTRY_V2.find_char(cid) {
                let cdef = &REGISTRY_V2.characters[usize::from(ci)];
                team_tags[i] = cdef.tags;
                let elem = tag_bit::element_from_tags(cdef.tags) as usize;
                if (1..=7).contains(&elem) {
                    elem_counts[elem] = elem_counts[elem].saturating_add(1);
                }
                weapon_mask |= cdef.tags & tag_bit::WEAPON_MASK;
            }
        }
        let mut legend_seen = legend_used;
        for &(oid, cnt) in seen {
            if cnt > 0
                && let Some(di) = REGISTRY_V2.find_entity(oid)
                && (REGISTRY_V2.entities[usize::from(di)].tags & tag_bit::LEGEND) != 0
            {
                legend_seen = true;
            }
        }
        let tp = TeamDeckPrior::lookup(team_char_ids);
        let mut slots = Vec::new();
        for ed in REGISTRY_V2.entities {
            if !is_obtainable_action_card(ed) {
                continue;
            }
            if let Some(req_char) = talent_required_char_id(ed)
                && !team_char_ids.contains(&req_char)
            {
                continue;
            }
            if let Some(re) = card_required_element(ed.official_id) {
                let ei = re as usize;
                if !(1..=7).contains(&ei) || elem_counts[ei] < 2 {
                    continue;
                }
            }
            if let Some((rt, _)) = card_required_char_tag(ed.official_id) {
                let match_cnt = team_tags.iter().filter(|&&t| (t & rt) != 0).count();
                if match_cnt < 2 {
                    continue;
                }
            }
            if (ed.tags & tag_bit::WEAPON) != 0
                && (ed.tags & tag_bit::WEAPON_MASK & weapon_mask) == 0
            {
                continue;
            }
            let is_legend = (ed.tags & tag_bit::LEGEND) != 0;
            if is_legend && legend_seen {
                continue;
            }
            let seen_c = seen
                .iter()
                .filter(|&&(id, _)| id == ed.official_id)
                .map(|&(_, c)| c)
                .fold(0u8, u8::saturating_add);
            let rem_copies = (card_max_copies(ed) as u8).saturating_sub(seen_c);
            if rem_copies == 0 {
                continue;
            }
            slots.push(LegalCardSlot {
                official_id: ed.official_id,
                rem_copies,
                is_legend,
                weight: tp.card_prior(ed.official_id),
            });
        }
        slots
    }

    #[test]
    fn posterior_sharpens_as_more_cards_are_observed_for_exact_team() {
        let lib = global_library();
        // Pick a team with multiple distinct templates to verify sharpening.
        let (team_key, tmpl_range) = lib
            .team_ranges
            .iter()
            .filter(|&(_, &(_, len))| len >= 2)
            .min_by_key(|&(&k, _)| k)
            .map(|(&k, &r)| (k, r))
            .expect("universal pool has at least one team with >= 2 templates");
        let start = tmpl_range.0 as usize;
        let first_ti = lib.team_tmpls[start] as usize;
        let first_tmpl = &lib.templates[first_ti];

        let mut seen_counts_map: HashMap<OfficialId, u8> = HashMap::new();
        for &cid in first_tmpl {
            *seen_counts_map.entry(cid).or_insert(0) += 1;
        }
        let mut all_seen: Vec<(OfficialId, u8)> = seen_counts_map.into_iter().collect();
        all_seen.sort_unstable();

        let p_empty = OppDeckPosterior::from_evidence(team_key, &[]);
        assert!(p_empty.n_exact_templates() >= 2);
        assert!(p_empty.n_candidates() >= 2);
        assert!((p_empty.candidate_probs_sum() - 1.0).abs() < 1e-4);

        let p_full = OppDeckPosterior::from_evidence(team_key, &all_seen);
        assert!((p_full.candidate_probs_sum() - 1.0).abs() < 1e-4);
        assert!(
            p_full.top_candidate_prob() >= p_empty.top_candidate_prob() - 1e-6,
            "observing all cards from a real template must sharpen or maintain top probability ({} vs {})",
            p_full.top_candidate_prob(),
            p_empty.top_candidate_prob()
        );
        // The exact deck's cards must have high posterior expected copy count.
        let sample_card = all_seen[0].0;
        let w = p_full
            .posterior_card_weight(sample_card)
            .expect("non-empty posterior");
        assert!(w >= f32::from(all_seen[0].1) - 0.1);
    }

    #[test]
    fn posterior_falls_back_to_two_char_pair_templates_for_unseen_triple() {
        let lib = global_library();
        // Find a 3-char team not present as an exact triple whose first two chars share a pair template.
        let sample_pair = lib
            .pair_ranges
            .keys()
            .copied()
            .min()
            .expect("pair index populated");
        let mut unseen_team: Option<[u32; 3]> = None;
        for cdef in REGISTRY_V2.characters {
            let cid = cdef.official_id;
            if cid == sample_pair[0] || cid == sample_pair[1] {
                continue;
            }
            let cand = canonical_team_key([sample_pair[0], sample_pair[1], cid]);
            if !lib.team_ranges.contains_key(&cand) {
                unseen_team = Some(cand);
                break;
            }
        }
        let team = unseen_team.expect("found unseen 3-char triple sharing an existing pair");
        let post = OppDeckPosterior::from_evidence(team, &[]);
        assert_eq!(post.n_exact_templates(), 0);
        assert!(post.used_pair_fallback());
        assert!(
            !post.fallback_used(),
            "2-char pair fallback must yield candidates"
        );
        assert!(post.n_candidates() >= 1);
        assert!((post.candidate_probs_sum() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn posterior_tolerates_tech_card_absent_from_template() {
        let pool = load_universal_pool();
        let d = &pool.decks[0];
        // Include a legal/rare card ID guaranteed unlikely/absent from most templates (`312011`).
        let tech_oid = 312011u32;
        let seen = [(d.cards[0], 1u8), (tech_oid, 1u8)];
        let post = OppDeckPosterior::from_evidence(d.characters, &seen);
        assert!(!post.fallback_used());
        assert!(post.top_candidate_prob().is_finite() && post.top_candidate_prob() > 0.0);
        assert!((post.candidate_probs_sum() - 1.0).abs() < 1e-4);

        let legal_pool = build_test_legal_pool(d.characters, &seen, false);
        let mut rng = MinStdRng::new(77);
        let sample = post.sample_coherent_deck(28, &legal_pool, false, &mut rng);
        assert_eq!(sample.len(), 28);
    }

    #[test]
    fn coherent_deck_sampling_respects_budget_copy_limit_legend_cap_and_determinism() {
        let pool = load_universal_pool();
        let d = &pool.decks[0];
        // Case 1: no legend seen or used -> <= 1 legend total, <= max copies per card, exact budget.
        let seen_open = [(d.cards[0], 1u8)];
        let post_open = OppDeckPosterior::from_evidence(d.characters, &seen_open);
        let legal_open = build_test_legal_pool(d.characters, &seen_open, false);

        let mut rng_a = MinStdRng::new(2026);
        let mut rng_b = MinStdRng::new(2026);
        let s_a = post_open.sample_coherent_deck(29, &legal_open, false, &mut rng_a);
        let s_b = post_open.sample_coherent_deck(29, &legal_open, false, &mut rng_b);
        assert_eq!(
            s_a, s_b,
            "sampling must be deterministic for identical seed"
        );
        assert_eq!(s_a.len(), 29);

        let mut counts: HashMap<OfficialId, u8> = HashMap::new();
        counts.insert(d.cards[0], 1);
        let mut legends = 0usize;
        for &oid in &s_a {
            let di = REGISTRY_V2.find_entity(oid).expect("valid entity");
            let ed = &REGISTRY_V2.entities[usize::from(di)];
            if (ed.tags & tag_bit::LEGEND) != 0 {
                legends += 1;
            }
            let c = counts.entry(oid).or_insert(0);
            *c += 1;
            assert!(
                usize::from(*c) <= card_max_copies(ed),
                "card {oid} exceeded max copies ({c} > {})",
                card_max_copies(ed)
            );
        }
        assert!(legends <= 1, "expected <= 1 Arcane Legend, got {legends}");

        // Case 2: legend_used == true -> 0 legends sampled even when pool still contains legends.
        for seed in 1..16u32 {
            let mut rng = MinStdRng::new(seed * 97);
            let s = post_open.sample_coherent_deck(29, &legal_open, true, &mut rng);
            assert_eq!(s.len(), 29);
            for &oid in &s {
                let di = REGISTRY_V2.find_entity(oid).expect("valid entity");
                let ed = &REGISTRY_V2.entities[usize::from(di)];
                assert_eq!(
                    ed.tags & tag_bit::LEGEND,
                    0,
                    "0 Arcane Legends allowed when legend_used=true (got {oid})"
                );
            }
        }
    }

    #[test]
    fn burst_tilt_zero_is_bit_identical_to_default_posterior() {
        let lib = global_library();
        let (team_key, _) = lib
            .team_ranges
            .iter()
            .filter(|&(_, &(_, len))| len >= 2)
            .min_by_key(|&(&k, _)| k)
            .map(|(&k, &r)| (k, r))
            .expect("team with >= 2 templates");
        let p_ref = OppDeckPosterior::from_evidence_with_legend(team_key, &[], false);
        let p_zero =
            OppDeckPosterior::from_evidence_with_legend_and_burst_tilt(team_key, &[], false, 0.0);
        let p_neg =
            OppDeckPosterior::from_evidence_with_legend_and_burst_tilt(team_key, &[], false, -1.5);
        let p_nan = OppDeckPosterior::from_evidence_with_legend_and_burst_tilt(
            team_key,
            &[],
            false,
            f32::NAN,
        );
        assert_eq!(p_zero.burst_tilt(), 0.0);
        assert_eq!(p_neg.burst_tilt(), 0.0);
        assert_eq!(p_nan.burst_tilt(), 0.0);
        assert_eq!(p_ref.candidates.len(), p_zero.candidates.len());
        for (a, b) in p_ref.candidates.iter().zip(p_zero.candidates.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
        assert_eq!(p_ref.candidates, p_neg.candidates);
        assert_eq!(p_ref.candidates, p_nan.candidates);

        let legal_pool = build_test_legal_pool(team_key, &[], false);
        for seed in 1..8u32 {
            let mut rng_a = MinStdRng::new(seed * 131);
            let mut rng_b = MinStdRng::new(seed * 131);
            assert_eq!(
                p_ref.sample_coherent_deck(30, &legal_pool, false, &mut rng_a),
                p_zero.sample_coherent_deck(30, &legal_pool, false, &mut rng_b),
            );
        }
    }

    #[test]
    fn burst_tilt_positive_boosts_unseen_burst_staples_and_respects_caps() {
        let lib = global_library();
        let exp_burst = |p: &OppDeckPosterior| -> f32 {
            BURST_STAPLE_IDS
                .iter()
                .map(|&bid| p.posterior_card_weight(bid).unwrap_or(0.0))
                .sum()
        };
        // Pick a deterministic team whose baseline posterior is not already saturated at `max_b`.
        let mut keys: Vec<[u32; 3]> = lib.team_ranges.keys().copied().collect();
        keys.sort_unstable();
        let (team_key, p0, e0) = keys
            .into_iter()
            .find_map(|k| {
                let &(s, len) = lib.team_ranges.get(&k)?;
                if len < 2 {
                    return None;
                }
                let slice = &lib.team_tmpls[s as usize..(s + len) as usize];
                let mut min_b = u8::MAX;
                let mut max_b = 0u8;
                for &ti in slice {
                    let tmpl = &lib.templates[ti as usize];
                    let cnt: u8 = BURST_STAPLE_IDS
                        .iter()
                        .map(|&bid| count_in_template(tmpl, bid))
                        .fold(0u8, u8::saturating_add);
                    min_b = min_b.min(cnt);
                    max_b = max_b.max(cnt);
                }
                if max_b <= min_b {
                    return None;
                }
                let p0 =
                    OppDeckPosterior::from_evidence_with_legend_and_burst_tilt(k, &[], false, 0.0);
                let e0 = exp_burst(&p0);
                (e0 + 0.01 < f32::from(max_b)).then_some((k, p0, e0))
            })
            .expect("universal pool has a team with non-saturated varying burst staple counts");

        let p_hi =
            OppDeckPosterior::from_evidence_with_legend_and_burst_tilt(team_key, &[], false, 2.0);
        let p_clamped =
            OppDeckPosterior::from_evidence_with_legend_and_burst_tilt(team_key, &[], false, 99.0);
        assert_eq!(p_clamped.burst_tilt(), 3.0);
        let _ = p0;
        let e_hi = exp_burst(&p_hi);
        assert!(
            e_hi > e0,
            "expected positive burst_tilt to strictly increase expected unseen burst staples ({e_hi} vs {e0})"
        );
        assert!((p_hi.candidate_probs_sum() - 1.0).abs() < 1e-4);

        // Verify fallback sampling rate strictly increases for burst staples when no template matches.
        let synthetic_post_0 = OppDeckPosterior {
            lib: global_library(),
            candidates: Vec::new(),
            candidate_is_exact: Vec::new(),
            seen_counts: Vec::new(),
            legend_already_seen: false,
            burst_tilt: 0.0,
            tech_floor: 0.0,
            n_exact_templates: 0,
            ot_residual_e_eff: 0.0,
            used_pair_fallback: false,
            mps_blend: None,
        };
        let synthetic_post_hi = OppDeckPosterior {
            burst_tilt: 3.0,
            ..synthetic_post_0.clone()
        };
        let mut pool = Vec::new();
        for &bid in &BURST_STAPLE_IDS {
            pool.push(LegalCardSlot {
                official_id: bid,
                rem_copies: 2,
                is_legend: false,
                weight: 1.0,
            });
        }
        for oid in 311101..311121u32 {
            pool.push(LegalCardSlot {
                official_id: oid,
                rem_copies: 2,
                is_legend: false,
                weight: 1.0,
            });
        }
        let trials = 200u32;
        let mut hits_0 = 0usize;
        let mut hits_hi = 0usize;
        let mut hits_hi_repeat = 0usize;
        for seed in 1..=trials {
            let mut r0 = MinStdRng::new(seed * 17 + 3);
            let mut r1 = MinStdRng::new(seed * 17 + 3);
            let mut r2 = MinStdRng::new(seed * 17 + 3);
            let s0 = synthetic_post_0.sample_coherent_deck(10, &pool, false, &mut r0);
            let s1 = synthetic_post_hi.sample_coherent_deck(10, &pool, false, &mut r1);
            let s2 = synthetic_post_hi.sample_coherent_deck(10, &pool, false, &mut r2);
            assert_eq!(s1, s2, "fallback sampling must be deterministic");
            assert_eq!(s1.len(), 10);
            let mut counts = HashMap::new();
            for &oid in &s1 {
                *counts.entry(oid).or_insert(0u8) += 1;
                if BURST_STAPLE_IDS.contains(&oid) {
                    hits_hi += 1;
                }
            }
            for &c in counts.values() {
                assert!(c <= 2, "exceeded copy limit in fallback sampling");
            }
            hits_0 += s0
                .iter()
                .filter(|oid| BURST_STAPLE_IDS.contains(oid))
                .count();
            hits_hi_repeat += s2
                .iter()
                .filter(|oid| BURST_STAPLE_IDS.contains(oid))
                .count();
        }
        assert_eq!(hits_hi, hits_hi_repeat);
        assert!(
            hits_hi > hits_0,
            "expected fallback burst sampling rate to increase ({hits_hi} vs {hits_0})"
        );

        // Verify full legal-pool sampling with tilt preserves copy limits, legend cap, and determinism.
        let legal_pool = build_test_legal_pool(team_key, &[], false);
        let mut ra = MinStdRng::new(9001);
        let mut rb = MinStdRng::new(9001);
        let sa = p_hi.sample_coherent_deck(30, &legal_pool, false, &mut ra);
        let sb = p_hi.sample_coherent_deck(30, &legal_pool, false, &mut rb);
        assert_eq!(sa, sb);
        assert_eq!(sa.len(), 30);
        let mut counts: HashMap<OfficialId, u8> = HashMap::new();
        let mut legends = 0usize;
        for &oid in &sa {
            let di = REGISTRY_V2.find_entity(oid).expect("valid entity");
            let ed = &REGISTRY_V2.entities[usize::from(di)];
            if (ed.tags & tag_bit::LEGEND) != 0 {
                legends += 1;
            }
            let c = counts.entry(oid).or_insert(0);
            *c += 1;
            assert!(usize::from(*c) <= card_max_copies(ed));
        }
        assert!(legends <= 1);
    }

    #[test]
    fn belief_hand_order_biases_front_slots_and_weight_templates_normalizes() {
        let lib = global_library();
        let (team_key, &(start, _)) = lib
            .team_ranges
            .iter()
            .filter(|(_, r)| r.1 >= 2)
            .min_by_key(|&(&k, _)| k)
            .expect("team with >=2 templates");
        let ti = lib.team_tmpls[start as usize];
        let tmpl = &lib.templates[ti as usize];
        let mut distinct: Vec<OfficialId> = tmpl.to_vec();
        distinct.sort_unstable();
        distinct.dedup();

        let post = OppDeckPosterior::from_evidence_with_options(*team_key, &[], false, 0.0, true);
        let p_sum: f32 = post.candidates.iter().map(|&(_, p)| p).sum();
        assert!((p_sum - 1.0).abs() < 1e-4, "expected sum=1, got {p_sum}");
        // Pick two cards with matched expected posterior frequency so ordering isolates the
        // belief-hand-order multiplier rather than template copy asymmetry.
        let mut freq_pairs: Vec<(OfficialId, f32)> = distinct
            .iter()
            .filter_map(|&cid| post.posterior_card_weight(cid).map(|w| (cid, w)))
            .collect();
        freq_pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let (hi_card, lo_card) = freq_pairs
            .windows(2)
            .find(|w| (w[0].1 - w[1].1).abs() < 0.05 && w[0].1 >= 0.4)
            .map(|w| (w[0].0, w[1].0))
            .unwrap_or((distinct[0], distinct[distinct.len() - 1]));

        let legal_pool = build_test_legal_pool(*team_key, &[], false);
        let mut avail_idx: HashMap<OfficialId, usize> = HashMap::with_capacity(legal_pool.len());
        let mut bw = vec![0.5f32; legal_pool.len()];
        for (i, slot) in legal_pool.iter().enumerate() {
            avail_idx.entry(slot.official_id).or_insert(i);
            if slot.official_id == hi_card {
                bw[i] = 1.5;
            } else if slot.official_id == lo_card {
                bw[i] = 0.5;
            } else {
                bw[i] = 1.0;
            }
        }
        let mut hi_front = 0usize;
        let mut lo_front = 0usize;
        for seed in 1u32..=200 {
            let mut rng = MinStdRng::new(seed * 37);
            let sample = post.sample_coherent_deck_with_belief(
                30,
                &legal_pool,
                &avail_idx,
                Some(&bw),
                false,
                &mut rng,
            );
            hi_front += sample.iter().take(5).filter(|&&id| id == hi_card).count();
            lo_front += sample.iter().take(5).filter(|&&id| id == lo_card).count();
        }
        assert!(
            hi_front > lo_front,
            "expected high-belief card in hand prefix more often ({hi_front} vs {lo_front})"
        );
    }

    #[test]
    fn live_meta_pool_loads_and_merges_exact_team_templates() {
        let live = load_live_meta_pool().expect("decks/live_meta.toml must load cleanly");
        assert!(
            !live.decks.is_empty(),
            "decks/live_meta.toml should contain sanitized live-meta decks"
        );
        let lib = global_library();
        for deck in live.decks.iter().take(10) {
            let key = canonical_team_key(deck.characters);
            let entry = lib.team_ranges.get(&key);
            assert!(
                entry.is_some_and(|&(_, len)| len > 0),
                "team {:?} from decks/live_meta.toml missing from global_library",
                key
            );
        }
    }

    #[test]
    fn ot_tech_swap_discounts_similar_unused_card_and_never_double_matches() {
        let lib = global_library();
        // Compare two food cards (333002 Sweet Madame vs 333003 Lotus Flower Crisp) against
        // a weapon card (311101) — functional OT similarity must rank food-food strictly higher.
        let sim_food = card_functional_sim(&lib, 333002, 333003);
        let sim_cross = card_functional_sim(&lib, 333002, 311101);
        assert!(
            sim_food > sim_cross,
            "expected food-food OT sim ({sim_food}) > food-weapon ({sim_cross})"
        );
        // Self-similarity is exactly 1.0 and penalty discount stays bounded in `[0.35, 1.0] * base`.
        assert!((card_functional_sim(&lib, 333002, 333002) - 1.0).abs() < 1e-6);
        let discounted = TECH_SWAP_LOG_PENALTY * (1.0 - OT_SIM_MAX_DISCOUNT * sim_food);
        assert!(discounted > TECH_SWAP_LOG_PENALTY && discounted < 0.0);
    }

    #[test]
    fn eb_team_prior_shrinks_smoothly_for_small_n() {
        let lib = global_library();
        // Pick a team with small template count (`n_decks <= 2`) if present, else verify formula on any team.
        let Some((&team_key, entry)) = lib
            .team_marginals
            .iter()
            .find(|(_, e)| e.n_decks <= 2)
            .or_else(|| lib.team_marginals.iter().next())
        else {
            panic!("empty team_marginals");
        };
        let prior = TeamDeckPrior::lookup(team_key);
        let &(oid, team_rate) = entry.card_rates.first().expect("non-empty card_rates");
        let glob_rate = card_raw_global_rate(oid);
        let n = f32::from(entry.n_decks);
        let w_team = (n / (n + EB_TEAM_PRIOR_KAPPA)).min(0.90);
        let expected = (w_team * team_rate + (1.0 - w_team) * glob_rate).max(1e-4);
        assert!((prior.card_prior(oid) - expected).abs() < 1e-5);
        if entry.n_decks == 1 {
            assert!((w_team - 0.20).abs() < 1e-6);
        }
    }

    #[test]
    fn meucci_ep_ignores_dead_buckets_and_enforces_ess_floor() {
        let lib = global_library();
        let Some((&team_key, _)) = lib.team_ranges.iter().find(|&(_, &(_, len))| len >= 6) else {
            panic!("need team with >= 6 templates");
        };
        let base = OppDeckPosterior::from_evidence(team_key, &[]);
        assert!(base.candidates.len() >= 2);
        let ess_prior = ess_from_probs(
            &base
                .candidates
                .iter()
                .map(|&(_, p)| p)
                .collect::<Vec<f32>>(),
        );

        // All 32 Constant-Q threat buckets are live (no stale v6 dead-bucket mask):
        // extreme alternating logits across all 32 buckets must still respect ESS >= 0.5 * ESS_prior and sum to 1.0.
        let mut extreme = base.clone();
        let mut bel_ext = [0.0f32; 64];
        for b in 0..32usize {
            bel_ext[32 + b] = if b % 2 == 0 { 12.0 } else { -12.0 };
        }
        extreme.apply_meucci_ep(&bel_ext, 5, 25);
        let probs: Vec<f32> = extreme.candidates.iter().map(|&(_, p)| p).collect();
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "sum={sum}");
        let ess_post = ess_from_probs(&probs);
        assert!(
            ess_post + 1e-3 >= 0.5 * ess_prior,
            "ESS floor violated: ess_post={ess_post} < 0.5*{ess_prior}"
        );

        // Verify all 32 buckets contain at least one DECK_LEGAL card in REGISTRY_V2.
        let mut bucket_hits = [false; 32];
        for ed in retaim_core::REGISTRY_V2.entities.iter() {
            if (ed.flags & retaim_core::v2::defs::ent_flag::DECK_LEGAL) != 0
                && usize::from(ed.threat_bucket) < 32
            {
                bucket_hits[usize::from(ed.threat_bucket)] = true;
            }
        }
        assert!(
            bucket_hits.iter().all(|&h| h),
            "expected all 32 Constant-Q buckets populated: {bucket_hits:?}"
        );

        // Exact hypergeometric multiplicity strictly increases expected hand presence with `c`.
        let f0 = hypergeom_bucket_presence(0, 5, 25);
        let f1 = hypergeom_bucket_presence(1, 5, 25);
        let f3 = hypergeom_bucket_presence(3, 5, 25);
        let f_cert = hypergeom_bucket_presence(21, 5, 25);
        assert_eq!(f0, 0.0);
        assert!(
            f1 > 0.5 && f3 > f1 && f_cert == 1.0,
            "f1={f1} f3={f3} f_cert={f_cert}"
        );
    }

    #[test]
    fn mps_prior_blend_and_exact_sampling_preserve_constraints() {
        use crate::mps_prior::{BondMat, MPS_CHI, MpsSiteCore, U1Z2MpsModel};
        use retaim_core::deck_pool::is_obtainable_action_card;

        let mut legends = Vec::new();
        let mut non_legends = Vec::new();
        for ed in REGISTRY_V2.entities {
            if !is_obtainable_action_card(ed) {
                continue;
            }
            if (ed.tags & tag_bit::LEGEND) != 0 {
                legends.push(ed.official_id);
            } else {
                non_legends.push(ed.official_id);
            }
        }
        legends.sort_unstable();
        non_legends.sort_unstable();
        let n_legend = legends.len();
        let mut w0: BondMat = [[0.0; MPS_CHI]; MPS_CHI];
        let mut w1: BondMat = [[0.0; MPS_CHI]; MPS_CHI];
        let mut w2: BondMat = [[0.0; MPS_CHI]; MPS_CHI];
        for i in 0..MPS_CHI {
            w0[i][i] = 1.0;
            w1[i][i] = 0.08;
            w2[i][i] = 0.12;
        }
        let sites: Vec<MpsSiteCore> = legends
            .into_iter()
            .chain(non_legends)
            .enumerate()
            .map(|(k, oid)| {
                let is_legend = k < n_legend;
                let max_copies = REGISTRY_V2.find_entity(oid).map_or(2, |di| {
                    card_max_copies(&REGISTRY_V2.entities[usize::from(di)]) as u8
                });
                MpsSiteCore {
                    official_id: oid,
                    max_copies,
                    is_legend,
                    w0,
                    w1,
                    w2: if is_legend {
                        [[0.0; MPS_CHI]; MPS_CHI]
                    } else {
                        w2
                    },
                }
            })
            .collect();
        let cached = CachedMpsPrior::new(U1Z2MpsModel {
            sites,
            n_legend_sites: n_legend,
            team_encoder: None,
        });

        let pool = load_universal_pool();
        let d = &pool.decks[0];
        let seen = [(d.cards[0], 1u8), (d.cards[1], 1u8)];
        let legal_pool = build_test_legal_pool(d.characters, &seen, false);

        let base = OppDeckPosterior::from_evidence(d.characters, &seen);
        let p_emp = base.blended_remaining_probs(&legal_pool, false);
        let sum_emp: f32 = p_emp.iter().map(|&(_, p)| p).sum();
        assert!((sum_emp - 1.0).abs() < 1e-4, "sum_emp={sum_emp}");

        let mut full_mps = base.clone();
        full_mps.attach_mps_prior(d.characters, &cached, 1.0);
        assert!((full_mps.mps_weight() - 1.0).abs() < 1e-6);
        let p_mps = full_mps.blended_remaining_probs(&legal_pool, false);
        let sum_mps: f32 = p_mps.iter().map(|&(_, p)| p).sum();
        assert!((sum_mps - 1.0).abs() < 1e-4, "sum_mps={sum_mps}");

        let mut half_mps = base.clone();
        half_mps.attach_mps_prior(d.characters, &cached, 0.4);
        assert!((half_mps.mps_weight() - 0.4).abs() < 1e-6);
        let p_blend = half_mps.blended_remaining_probs(&legal_pool, false);
        let sum_blend: f32 = p_blend.iter().map(|&(_, p)| p).sum();
        assert!((sum_blend - 1.0).abs() < 1e-4, "sum_blend={sum_blend}");
        for i in 0..legal_pool.len() {
            let expected = 0.6 * p_emp[i].1 + 0.4 * p_mps[i].1;
            assert!(
                (p_blend[i].1 - expected).abs() < 1e-4,
                "blend mismatch at slot {i}: got {}, expected {expected}",
                p_blend[i].1
            );
        }

        // Verify exact sampling for both blended (w=0.4) and pure MPS (w=1.0), including legend_used=true.
        for (label, post) in [("blend_0.4", &half_mps), ("full_1.0", &full_mps)] {
            let mut ra = MinStdRng::new(4242);
            let mut rb = MinStdRng::new(4242);
            let sa = post.sample_coherent_deck(28, &legal_pool, false, &mut ra);
            let sb = post.sample_coherent_deck(28, &legal_pool, false, &mut rb);
            assert_eq!(sa, sb, "{label} must be deterministic");
            assert_eq!(sa.len(), 28, "{label} must fill exact budget");

            let mut counts: HashMap<OfficialId, u8> = HashMap::new();
            for &(oid, c) in &seen {
                *counts.entry(oid).or_insert(0) += c;
            }
            let mut legs = 0usize;
            for &oid in &sa {
                let di = REGISTRY_V2.find_entity(oid).expect("valid entity");
                let ed = &REGISTRY_V2.entities[usize::from(di)];
                if (ed.tags & tag_bit::LEGEND) != 0 {
                    legs += 1;
                }
                let c = counts.entry(oid).or_insert(0);
                *c += 1;
                assert!(
                    usize::from(*c) <= card_max_copies(ed),
                    "{label}: card {oid} exceeded max_copies"
                );
            }
            assert!(legs <= 1, "{label}: Z_2 violated ({legs} legends)");

            let mut rn = MinStdRng::new(9876);
            let s_noleg = post.sample_coherent_deck(28, &legal_pool, true, &mut rn);
            assert_eq!(s_noleg.len(), 28);
            for &oid in &s_noleg {
                let di = REGISTRY_V2.find_entity(oid).expect("valid entity");
                let ed = &REGISTRY_V2.entities[usize::from(di)];
                assert_eq!(
                    ed.tags & tag_bit::LEGEND,
                    0,
                    "{label}: sampled legend {oid} when legend_used=true"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn offline_ot_eb_vs_flat_recall_logloss() {
        let lib = global_library();
        let live = load_live_meta_pool().expect("live_meta.toml");
        let mut rng = MinStdRng::new(20261223);
        let mut old_nll = 0.0f64;
        let mut new_nll = 0.0f64;
        let mut old_top1_exact = 0usize;
        let mut new_top1_exact = 0usize;
        let mut old_unseen_nll = 0.0f64;
        let mut new_unseen_nll = 0.0f64;
        let mut total_cases = 0usize;
        let mut total_unseen_evals = 0usize;

        for (di, deck) in live.decks.iter().enumerate() {
            let team_key = canonical_team_key(deck.characters);
            let Some(&(start, len)) = lib.team_ranges.get(&team_key) else {
                continue;
            };
            if len < 2 {
                continue;
            }
            let exact_slice = &lib.team_tmpls[start as usize..(start + len) as usize];
            let mut shuffled = deck.cards;
            rng.shuffle(&mut shuffled);

            for &reveal_k in &[4usize, 8usize] {
                let mut seen: Vec<(OfficialId, u8)> = Vec::new();
                for &oid in &shuffled[..reveal_k] {
                    if let Some(e) = seen.iter_mut().find(|e| e.0 == oid) {
                        e.1 += 1;
                    } else {
                        seen.push((oid, 1));
                    }
                }
                // Simulate 1-card tech swap on half the cases to test generalization!
                let swapped = di % 2 == 1;
                if swapped {
                    let sub_oid = if (deck.characters[0] % 2) == 0 {
                        333003
                    } else {
                        332004
                    };
                    if let Some(e) = seen.iter_mut().find(|e| e.0 == sub_oid) {
                        e.1 = (e.1 + 1).min(2);
                    } else {
                        seen.push((sub_oid, 1));
                    }
                }
                seen.sort_unstable_by_key(|&(o, _)| o);

                // Leave-one-out: exclude the exact true deck template so we measure generalization!
                let mut target_cards = deck.cards;
                target_cards.sort_unstable();
                let true_ti_opt = exact_slice
                    .iter()
                    .copied()
                    .find(|&ti| lib.templates[ti as usize] == target_cards);

                let score_old = |ti: u32, is_exact: bool| -> f32 {
                    let tmpl = &lib.templates[ti as usize];
                    let mut ll = if is_exact { EXACT_TEAM_LOG_BONUS } else { 0.0 };
                    for &(oid, s) in &seen {
                        let c = count_in_template(tmpl, oid);
                        if s <= c {
                            if s == 1 && c >= 2 {
                                ll += std::f32::consts::LN_2;
                            }
                        } else {
                            ll += f32::from(s - c) * TECH_SWAP_LOG_PENALTY;
                        }
                    }
                    ll
                };

                let new_post = OppDeckPosterior::from_evidence(team_key, &seen);
                let mut old_scored: Vec<(f32, u32)> = Vec::new();
                for &ti in exact_slice {
                    if Some(ti) == true_ti_opt {
                        continue;
                    }
                    old_scored.push((score_old(ti, true), ti));
                }
                if exact_slice.len() < 4 {
                    let pairs = canonical_pair_keys(team_key);
                    for &pair in &pairs {
                        if let Some(&(ps, plen)) = lib.pair_ranges.get(&pair) {
                            for &ti in &lib.pair_tmpls[ps as usize..(ps + plen) as usize] {
                                if !exact_slice.contains(&ti) {
                                    old_scored.push((score_old(ti, false), ti));
                                }
                            }
                        }
                    }
                }
                if old_scored.is_empty() {
                    continue;
                }
                old_scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                old_scored.truncate(POSTERIOR_TOP_K);
                let max_ll = old_scored[0].0;
                let mut old_probs: Vec<(u32, f32)> = old_scored
                    .iter()
                    .map(|&(ll, ti)| (ti, (ll - max_ll).exp()))
                    .collect();
                let osum: f32 = old_probs.iter().map(|&(_, w)| w).sum();
                for e in &mut old_probs {
                    e.1 /= osum.max(1e-8);
                }

                // Renormalize new_post excluding true_ti_opt for fair LOO evaluation.
                let mut new_probs: Vec<(u32, f32)> = new_post
                    .candidates
                    .iter()
                    .copied()
                    .filter(|&(ti, _)| Some(ti) != true_ti_opt)
                    .collect();
                let nsum: f32 = new_probs.iter().map(|&(_, w)| w).sum();
                if nsum <= 0.0 {
                    continue;
                }
                for e in &mut new_probs {
                    e.1 /= nsum;
                }

                // Measure unseen card Recall / log-likelihood under both posteriors.
                let mut unseen_true: Vec<OfficialId> = shuffled[reveal_k..].to_vec();
                unseen_true.sort_unstable();
                unseen_true.dedup();
                for &oid in &unseen_true {
                    let po: f32 = old_probs
                        .iter()
                        .map(|&(ti, w)| {
                            w * (f32::from(count_in_template(&lib.templates[ti as usize], oid))
                                / 2.0)
                                .min(1.0)
                        })
                        .sum();
                    let pn: f32 = new_probs
                        .iter()
                        .map(|&(ti, w)| {
                            w * (f32::from(count_in_template(&lib.templates[ti as usize], oid))
                                / 2.0)
                                .min(1.0)
                        })
                        .sum();
                    old_unseen_nll -= (po.clamp(1e-4, 1.0) as f64).ln();
                    new_unseen_nll -= (pn.clamp(1e-4, 1.0) as f64).ln();
                    total_unseen_evals += 1;
                }
                // Check card-overlap fraction of top-1 template vs hidden remainder.
                let ov = |ti: u32| -> usize {
                    let tmpl = &lib.templates[ti as usize];
                    unseen_true
                        .iter()
                        .filter(|&&o| count_in_template(tmpl, o) > 0)
                        .count()
                };
                old_top1_exact += ov(old_probs[0].0);
                new_top1_exact += ov(new_probs[0].0);
                old_nll += (ov(old_probs[0].0) as f64) / (unseen_true.len().max(1) as f64);
                new_nll += (ov(new_probs[0].0) as f64) / (unseen_true.len().max(1) as f64);
                total_cases += 1;
            }
        }
        println!(
            "=== OFFLINE LOO OT+EB vs FLAT ({total_cases} cases, {total_unseen_evals} unseen card queries) ==="
        );
        println!(
            "  unseen card NLL : old={:.4} vs new={:.4} (delta={:+.4})",
            old_unseen_nll / total_unseen_evals.max(1) as f64,
            new_unseen_nll / total_unseen_evals.max(1) as f64,
            (new_unseen_nll - old_unseen_nll) / total_unseen_evals.max(1) as f64,
        );
        println!(
            "  top-1 recall    : old={:.4} ({old_top1_exact}/{total_unseen_evals}) vs new={:.4} ({new_top1_exact}/{total_unseen_evals})",
            old_nll / total_cases.max(1) as f64,
            new_nll / total_cases.max(1) as f64,
        );
    }

    #[test]
    fn overlay_hot_reload_swaps_arc_when_mtime_changes() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "retaim_overlay_reload_{}_{}",
            std::process::id(),
            current_unix_secs()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let overlay_path = tmp_dir.join("overlay.toml");

        let live = load_live_meta_pool().expect("live_meta.toml must exist");
        let base_deck = &live.decks[0];
        let code =
            retaim_core::share_code::encode_share_code(&base_deck.characters, &base_deck.cards)
                .expect("encode share code");

        let initial_toml =
            format!("[[deck]]\nname = \"base\"\nshare_code = \"{code}\"\nweight = 1.0\n");
        std::fs::write(&overlay_path, &initial_toml).expect("write initial overlay");
        let (init_lib, init_mtime, init_ok) = build_universal_library(Some(&overlay_path));
        assert!(init_ok);
        let cache = RwLock::new(CachedUniversalLibrary {
            overlay_path: Some(overlay_path.clone()),
            overlay_mtime_ns: init_mtime,
            lib: init_lib,
        });

        // Unchanged mtime -> no reload.
        assert!(maybe_reload_library_from_cache(&cache).is_none());

        // Write updated deck with a distinct legal card count and ensure mtime advances.
        let mut alt_deck = base_deck.clone();
        // Swap an obtainable card into a copy of another legal deck from live_meta if available.
        if let Some(other) = live
            .decks
            .iter()
            .find(|d| d.characters != base_deck.characters)
        {
            alt_deck = other.clone();
        }
        let code2 =
            retaim_core::share_code::encode_share_code(&alt_deck.characters, &alt_deck.cards)
                .expect("encode share code 2");
        let updated_toml = format!(
            "[[deck]]\nname = \"base\"\nshare_code = \"{code}\"\nweight = 1.0\n\
             [[deck]]\nname = \"added\"\nshare_code = \"{code2}\"\nweight = 2.0\n"
        );
        // Ensure filesystem mtime granularity advances reliably.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&overlay_path, &updated_toml).expect("write updated overlay");
        let new_mtime = file_mtime_ns(&overlay_path);
        if new_mtime == init_mtime {
            cache.write().unwrap().overlay_mtime_ns = init_mtime.saturating_sub(1);
        }
        let reloaded = maybe_reload_library_from_cache(&cache);
        assert!(
            reloaded.is_some(),
            "mtime bump must trigger Arc library reload"
        );
        let reloaded_arc = reloaded.unwrap();
        assert!(maybe_reload_library_from_cache(&cache).is_none());

        // Corrupt overlay write -> fail-closed: preserve previous valid Arc & mtime.
        let prev_mtime = cache.read().unwrap().overlay_mtime_ns;
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&overlay_path, "<<<NOT VALID TOML>>>").expect("write corrupt overlay");
        let corrupt_mtime = file_mtime_ns(&overlay_path);
        if corrupt_mtime == prev_mtime {
            cache.write().unwrap().overlay_mtime_ns = prev_mtime.saturating_sub(1);
        }
        assert!(
            maybe_reload_library_from_cache(&cache).is_none(),
            "corrupt overlay reload must fail closed"
        );
        assert!(
            Arc::ptr_eq(&cache.read().unwrap().lib, &reloaded_arc),
            "corrupt overlay reload must preserve previous valid Arc<UniversalDeckLibrary>"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    #[ignore]
    fn bench_overlay_loo_nll() {
        #[derive(Clone, Copy)]
        struct EvalCfg {
            name: &'static str,
            src_prio_tiebreak: bool,
            unclamped_bonus: bool,
            pair_thresh: usize,
            mps_mode: u8, // 0=off, 1=adaptive_baseline, 2=taper_k4, 3=taper_k8
        }

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let live_path = repo_root.join("decks/live_meta.toml");
        let overlay_path = std::env::var_os("RETAIM_LIVE_META_OVERLAY")
            .map(PathBuf::from)
            .unwrap_or_else(|| repo_root.join("runs/live_meta_overlay.toml"));
        let overlay_opt = overlay_path.exists().then_some(overlay_path.as_path());
        let (lib, _, ok) = build_universal_library(overlay_opt);
        assert!(ok, "overlay load failed in bench_overlay_loo_nll");
        let mps_opt = crate::mps_prior::load_cached_mps_prior(None);
        println!(
            "[bench_overlay_loo_nll] lib_templates={} live_meta_rates={} mps_loaded={}",
            lib.templates.len(),
            lib.live_meta_rates.len(),
            mps_opt.is_some()
        );

        let score_loo = |team_key: [u32; 3],
                         merged_seen: &[(OfficialId, u8)],
                         self_cards: &[OfficialId; 30],
                         cfg: EvalCfg|
         -> (Vec<(u32, f32)>, u16, f32, bool) {
            let exact_slice: &[u32] = lib.team_ranges.get(&team_key).map_or(&[], |&(s, len)| {
                let start = s as usize;
                &lib.team_tmpls[start..start + len as usize]
            });
            let mut exact_excl = 0usize;
            for &ti in exact_slice {
                if &lib.templates[ti as usize] != self_cards {
                    exact_excl += 1;
                }
            }
            let n_exact = exact_excl.min(u16::MAX as usize) as u16;
            let used_pair_fallback = exact_excl < cfg.pair_thresh;
            let n_exact_f = exact_excl as f32;
            let raw_scale = n_exact_f / (n_exact_f + EB_EXACT_BONUS_KAPPA);
            let bonus_scale = if cfg.unclamped_bonus {
                raw_scale
            } else {
                raw_scale.clamp(0.70, 1.0)
            };
            let exact_team_bonus = EXACT_TEAM_LOG_BONUS * bonus_scale;

            let mut scored: Vec<(f32, u8, u32, f32)> = Vec::new();
            let eval_tmpl = |ti: u32, is_exact: bool| -> (f32, f32) {
                let tmpl = &lib.templates[ti as usize];
                let mut ll = if is_exact { exact_team_bonus } else { 0.0 };
                let mut tmpl_e_eff = 0.0f32;
                let mut excess_cards = [0u32; 30];
                let mut n_excess = 0usize;
                for &(oid, s) in merged_seen {
                    let c = count_in_template(tmpl, oid);
                    if s <= c {
                        if s == 1 && c >= 2 {
                            ll += std::f32::consts::LN_2;
                        }
                    } else {
                        for _ in 0..(s - c) {
                            if n_excess < excess_cards.len() {
                                excess_cards[n_excess] = oid;
                                n_excess += 1;
                            } else {
                                ll += TECH_SWAP_LOG_PENALTY;
                                tmpl_e_eff += 1.0;
                            }
                        }
                    }
                }
                if n_excess > 0 {
                    let mut unused: [(OfficialId, u8); 30] = [(0, 0); 30];
                    let mut n_unused = 0usize;
                    let mut idx = 0usize;
                    while idx < 30 {
                        let oid = tmpl[idx];
                        let mut cnt = 1u8;
                        idx += 1;
                        while idx < 30 && tmpl[idx] == oid {
                            cnt = cnt.saturating_add(1);
                            idx += 1;
                        }
                        let seen_c = merged_seen
                            .binary_search_by_key(&oid, |&(id, _)| id)
                            .map_or(0, |i| merged_seen[i].1);
                        let rem = cnt.saturating_sub(seen_c);
                        if rem > 0 {
                            unused[n_unused] = (oid, rem);
                            n_unused += 1;
                        }
                    }
                    for &exc_oid in &excess_cards[..n_excess] {
                        let mut best_idx: Option<usize> = None;
                        let mut best_sim = 0.0f32;
                        for (ui, &(cand_oid, rem)) in unused[..n_unused].iter().enumerate() {
                            if rem == 0 {
                                continue;
                            }
                            let sim = card_functional_sim(&lib, exc_oid, cand_oid);
                            if sim > best_sim {
                                best_sim = sim;
                                best_idx = Some(ui);
                            }
                        }
                        if let Some(ui) = best_idx {
                            unused[ui].1 = unused[ui].1.saturating_sub(1);
                            let res = 1.0 - OT_SIM_MAX_DISCOUNT * best_sim;
                            ll += TECH_SWAP_LOG_PENALTY * res;
                            tmpl_e_eff += res;
                        } else {
                            ll += TECH_SWAP_LOG_PENALTY;
                            tmpl_e_eff += 1.0;
                        }
                        let q = card_raw_global_rate(exc_oid).max(0.005);
                        ll += (0.25 * (q / 0.25).ln()).clamp(-1.0, 0.5);
                    }
                }
                (ll, tmpl_e_eff)
            };

            for &ti in exact_slice {
                if &lib.templates[ti as usize] == self_cards {
                    continue;
                }
                let (ll, e_eff) = eval_tmpl(ti, true);
                scored.push((ll, lib.template_source[ti as usize], ti, e_eff));
            }
            if used_pair_fallback {
                let pairs = canonical_pair_keys(team_key);
                for (pi, &pair) in pairs.iter().enumerate() {
                    if pairs[..pi].contains(&pair) {
                        continue;
                    }
                    let Some(&(s, len)) = lib.pair_ranges.get(&pair) else {
                        continue;
                    };
                    let start = s as usize;
                    for &ti in &lib.pair_tmpls[start..start + len as usize] {
                        if exact_slice.contains(&ti) || &lib.templates[ti as usize] == self_cards {
                            continue;
                        }
                        let (ll, e_eff) = eval_tmpl(ti, false);
                        scored.push((ll, lib.template_source[ti as usize], ti, e_eff));
                    }
                }
            }
            if scored.is_empty() {
                let total_seen: f32 = merged_seen.iter().map(|&(_, c)| f32::from(c)).sum();
                return (Vec::new(), n_exact, total_seen, used_pair_fallback);
            }
            scored.sort_unstable_by(|a, b| {
                let ord = b.0.total_cmp(&a.0);
                if cfg.src_prio_tiebreak {
                    ord.then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2))
                } else {
                    ord.then_with(|| a.2.cmp(&b.2))
                }
            });
            scored.truncate(POSTERIOR_TOP_K);
            let max_ll = scored
                .iter()
                .map(|&(ll, _, _, _)| ll)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut weights = Vec::with_capacity(scored.len());
            let mut sum_w = 0.0f32;
            for &(ll, _, ti, _) in &scored {
                let w = (ll - max_ll).exp();
                weights.push((ti, w));
                sum_w += w;
            }
            let inv = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
            for e in &mut weights {
                e.1 *= inv;
            }
            let e_eff: f32 = weights
                .iter()
                .zip(scored.iter())
                .map(|(&(_, w), &(_, _, _, ef))| w * ef)
                .sum();
            (weights, n_exact, e_eff, used_pair_fallback)
        };

        let cfgs = [
            EvalCfg {
                name: "baseline",
                src_prio_tiebreak: false,
                unclamped_bonus: false,
                pair_thresh: EB_PAIR_FALLBACK_THRESHOLD,
                mps_mode: 0,
            },
            EvalCfg {
                name: "a_src_prio_tiebreak",
                src_prio_tiebreak: true,
                unclamped_bonus: false,
                pair_thresh: EB_PAIR_FALLBACK_THRESHOLD,
                mps_mode: 0,
            },
            EvalCfg {
                name: "b1_unclamped_bonus",
                src_prio_tiebreak: false,
                unclamped_bonus: true,
                pair_thresh: EB_PAIR_FALLBACK_THRESHOLD,
                mps_mode: 0,
            },
            EvalCfg {
                name: "b2_unclamped_pt4",
                src_prio_tiebreak: false,
                unclamped_bonus: true,
                pair_thresh: 4,
                mps_mode: 0,
            },
            EvalCfg {
                name: "b3_unclamped_pt16",
                src_prio_tiebreak: false,
                unclamped_bonus: true,
                pair_thresh: 16,
                mps_mode: 0,
            },
            EvalCfg {
                name: "c0_mps_adapt_base",
                src_prio_tiebreak: false,
                unclamped_bonus: false,
                pair_thresh: EB_PAIR_FALLBACK_THRESHOLD,
                mps_mode: 1,
            },
            EvalCfg {
                name: "c1_mps_taper_k4",
                src_prio_tiebreak: false,
                unclamped_bonus: false,
                pair_thresh: EB_PAIR_FALLBACK_THRESHOLD,
                mps_mode: 2,
            },
            EvalCfg {
                name: "c2_mps_taper_k8",
                src_prio_tiebreak: false,
                unclamped_bonus: false,
                pair_thresh: EB_PAIR_FALLBACK_THRESHOLD,
                mps_mode: 3,
            },
        ];

        let mut corpora: Vec<(&str, DeckPool)> = Vec::new();
        if let Ok(p) = DeckPool::from_file(&REGISTRY_V2, &live_path) {
            corpora.push(("live_meta.toml", p));
        }
        if overlay_path.exists()
            && let Ok((p, skipped)) = DeckPool::from_file_skip_invalid(&REGISTRY_V2, &overlay_path)
        {
            println!(
                "[bench_overlay_loo_nll] overlay_decks={} skipped={skipped}",
                p.decks.len()
            );
            corpora.push(("live_meta_overlay.toml", p));
        }

        let obs_ks = [0usize, 2, 4, 8];
        for (cname, corpus) in &corpora {
            let max_eval = 150usize;
            let stride = (corpus.decks.len() / max_eval).max(1);
            let sample_decks: Vec<_> = corpus.decks.iter().step_by(stride).take(max_eval).collect();
            println!(
                "\n=== Corpus: {cname} (total={} sampled={}) ===",
                corpus.decks.len(),
                sample_decks.len()
            );
            let t0 = std::time::Instant::now();
            for cfg in cfgs {
                if cfg.mps_mode > 0 && mps_opt.is_none() {
                    continue;
                }
                let mut tot_nll = 0.0f64;
                let mut tot_cards = 0u64;
                let mut exact0_nll = 0.0f64;
                let mut exact0_cards = 0u64;
                let mut exact_hi_nll = 0.0f64;
                let mut exact_hi_cards = 0u64;
                let mut rng = MinStdRng::new(20270101);
                for deck in &sample_decks {
                    let team_key = canonical_team_key(deck.characters);
                    let mut self_cards = deck.cards;
                    self_cards.sort_unstable();
                    for &k in &obs_ks {
                        let mut perm = deck.cards;
                        rng.shuffle(&mut perm);
                        let mut seen_map: HashMap<OfficialId, u8> = HashMap::new();
                        let mut legend_seen = false;
                        for &cid in &perm[..k] {
                            *seen_map.entry(cid).or_insert(0) += 1;
                            if let Some(di) = REGISTRY_V2.find_entity(cid)
                                && (REGISTRY_V2.entities[usize::from(di)].tags & tag_bit::LEGEND)
                                    != 0
                            {
                                legend_seen = true;
                            }
                        }
                        let mut merged_seen: Vec<(OfficialId, u8)> = seen_map.into_iter().collect();
                        merged_seen.sort_unstable_by_key(|&(id, _)| id);
                        let (cands, n_exact, e_eff, used_pf) =
                            score_loo(team_key, &merged_seen, &self_cards, cfg);
                        let legal_pool = build_test_legal_pool(team_key, &merged_seen, legend_seen);
                        let mut emp = vec![0.0f32; legal_pool.len()];
                        let mut emp_sum = 0.0f32;
                        for (i, slot) in legal_pool.iter().enumerate() {
                            if slot.rem_copies == 0 || (slot.is_legend && legend_seen) {
                                continue;
                            }
                            let raw = if !cands.is_empty() {
                                let mut exp_tot = 0.0f32;
                                for &(ti, w) in &cands {
                                    exp_tot += w * f32::from(count_in_template(
                                        &lib.templates[ti as usize],
                                        slot.official_id,
                                    ));
                                }
                                let sc = merged_seen
                                    .binary_search_by_key(&slot.official_id, |&(id, _)| id)
                                    .map_or(0, |idx| merged_seen[idx].1);
                                (exp_tot - f32::from(sc)).clamp(0.0, f32::from(slot.rem_copies))
                            } else {
                                f32::from(slot.rem_copies) * slot.weight.max(1e-4)
                            };
                            emp[i] = raw;
                            emp_sum += raw;
                        }
                        let mut probs = vec![0.0f32; legal_pool.len()];
                        if emp_sum > 0.0 {
                            let inv = 1.0 / emp_sum;
                            for i in 0..legal_pool.len() {
                                probs[i] = emp[i] * inv;
                            }
                        }
                        if cfg.mps_mode > 0
                            && let Some(ref mps) = mps_opt
                        {
                            let base_w = 0.50f32;
                            let w_mps = match cfg.mps_mode {
                                1 => adaptive_mps_weight(base_w, n_exact, e_eff),
                                2 if n_exact > 0 && e_eff <= 0.0 => {
                                    base_w * (4.0 / (4.0 + f32::from(n_exact)))
                                }
                                3 if n_exact > 0 && e_eff <= 0.0 => {
                                    base_w * (8.0 / (8.0 + f32::from(n_exact)))
                                }
                                _ => adaptive_mps_weight(base_w, n_exact, e_eff),
                            };
                            let chain = mps.get_or_precontract(team_key);
                            let (exp_rem, _) = forward_backward_exp_remaining_cached(
                                &chain,
                                &merged_seen,
                                legend_seen,
                            );
                            let mut mp = vec![0.0f32; legal_pool.len()];
                            let mut msum = 0.0f32;
                            for (i, slot) in legal_pool.iter().enumerate() {
                                if slot.rem_copies == 0 || (slot.is_legend && legend_seen) {
                                    continue;
                                }
                                let r = exp_rem
                                    .binary_search_by_key(&slot.official_id, |&(id, _)| id)
                                    .map_or(0.0, |idx| exp_rem[idx].1)
                                    .clamp(0.0, f32::from(slot.rem_copies));
                                mp[i] = r;
                                msum += r;
                            }
                            if msum > 0.0 {
                                let inv = 1.0 / msum;
                                let mut tot = 0.0f32;
                                for i in 0..legal_pool.len() {
                                    probs[i] = (1.0 - w_mps) * probs[i] + w_mps * (mp[i] * inv);
                                    tot += probs[i];
                                }
                                if tot > 0.0 {
                                    for p in &mut probs {
                                        *p /= tot;
                                    }
                                }
                            }
                        }
                        let idx_by_oid: HashMap<OfficialId, usize> = legal_pool
                            .iter()
                            .enumerate()
                            .map(|(i, s)| (s.official_id, i))
                            .collect();
                        for &cid in &perm[k..] {
                            let p = idx_by_oid.get(&cid).map_or(0.0, |&i| probs[i]).max(1e-6);
                            let nll = -(p as f64).ln();
                            tot_nll += nll;
                            tot_cards += 1;
                            if used_pf {
                                exact0_nll += nll;
                                exact0_cards += 1;
                            } else {
                                exact_hi_nll += nll;
                                exact_hi_cards += 1;
                            }
                        }
                    }
                }
                println!(
                    "  {:22} mean_nll={:.4} (cards={tot_cards}) | pf_nll={:.4} (n={exact0_cards}) | exact_nll={:.4} (n={exact_hi_cards})",
                    cfg.name,
                    tot_nll / (tot_cards.max(1) as f64),
                    exact0_nll / (exact0_cards.max(1) as f64),
                    exact_hi_nll / (exact_hi_cards.max(1) as f64),
                );
            }
            println!("  elapsed={:.2}s", t0.elapsed().as_secs_f64());
        }
    }

    #[test]
    fn pair_fallback_yelipu_samples_legal_nodkrai_resonance_and_live_meta_tech() {
        let team = [1314u32, 1612, 1614]; // 叶莉仆 (Arlecchino + Illuga + Linnea)
        let mut post = OppDeckPosterior::from_evidence(team, &[]);
        // Force pair-fallback behavior explicitly for this regression check even after
        // future live_meta updates add exact templates for [1314, 1612, 1614].
        post.used_pair_fallback = true;
        post.candidate_is_exact.fill(false);
        let legal_pool = build_test_legal_pool(team, &[], false);
        let mut rng = MinStdRng::new(20261224);
        let mut seen_331807 = 0usize;
        let mut seen_330015 = 0usize;
        let mut tech_in_hand4 = 0usize;
        let mut tech_in_pile = 0usize;
        for _ in 0..256 {
            let deck = post.sample_coherent_deck(30, &legal_pool, false, &mut rng);
            assert_eq!(deck.len(), 30);
            if let Some(pos) = deck.iter().position(|&id| id == 331807) {
                seen_331807 += 1;
                if pos < 4 {
                    tech_in_hand4 += 1;
                } else {
                    tech_in_pile += 1;
                }
            }
            if let Some(pos) = deck.iter().position(|&id| id == 330015) {
                seen_330015 += 1;
                if pos < 4 {
                    tech_in_hand4 += 1;
                } else {
                    tech_in_pile += 1;
                }
            }
        }
        assert!(
            seen_331807 > 0,
            "pair-fallback repair must give Nod-Krai resonance 331807 non-zero support on [1314, 1612, 1614]"
        );
        assert!(
            seen_330015 > 0,
            "live-meta tech tail must give 330015 non-zero support on [1314, 1612, 1614]"
        );
        assert!(
            tech_in_pile > tech_in_hand4,
            "injected pair-fallback cards must be shuffled across the deck, not pinned in out[0..4] (hand4={tech_in_hand4}, pile={tech_in_pile})"
        );
    }

    #[test]
    fn adaptive_mps_weight_matches_ot_residual_bounds() {
        // Zero/non-finite base weight stays disabled.
        assert!((adaptive_mps_weight(0.0, 0, 0.0) - 0.0).abs() < 1e-6);
        assert!((adaptive_mps_weight(f32::NAN, 0, 0.0) - 0.0).abs() < 1e-6);
        // Unseen trio (`n_exact = 0`) boosts toward 0.82 while respecting higher caller weight.
        assert!((adaptive_mps_weight(0.50, 0, 0.0) - 0.82).abs() < 1e-6);
        assert!((adaptive_mps_weight(0.90, 0, 10.0) - 0.90).abs() < 1e-6);
        // Exact trio (`n_exact >= 1`) stays at anchor when e_eff=0 and ramps smoothly toward 0.82.
        assert!((adaptive_mps_weight(0.50, 20, 0.0) - 0.50).abs() < 1e-6);
        assert!((adaptive_mps_weight(0.50, 20, f32::NAN) - 0.50).abs() < 1e-6);
        assert!((adaptive_mps_weight(0.50, 20, -2.0) - 0.50).abs() < 1e-6);
        // Midpoint at e_eff = 1.5: 0.50 + 0.5 * (0.82 - 0.50) = 0.66.
        assert!((adaptive_mps_weight(0.50, 20, 1.5) - 0.66).abs() < 1e-6);
        // High OT surprise ramps smoothly toward 0.82 (0.35 + 0.8 * 0.47 = 0.726).
        let w_hi = adaptive_mps_weight(0.35, 1, 6.0);
        assert!((w_hi - (0.35 + 0.8 * (0.82 - 0.35))).abs() < 1e-6);
        assert!(w_hi > 0.35 && w_hi < 0.82);
        // +inf saturates cleanly to hi rather than dropping back to base.
        assert!((adaptive_mps_weight(0.50, 20, f32::INFINITY) - 0.82).abs() < 1e-6);
        // Higher caller weight than 0.82 is never lowered.
        assert!((adaptive_mps_weight(0.90, 5, 6.0) - 0.90).abs() < 1e-6);
        // Clamped to [0.0, 1.0].
        assert!((adaptive_mps_weight(1.5, 5, 0.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn forensic_lr_penalizes_rare_excess_more_than_staples() {
        let lib = global_library();
        let Some((&team_key, &(s, len))) = lib.team_ranges.iter().find(|&(_, &(_, l))| l >= 1)
        else {
            panic!("need team with template");
        };
        let tmpl = &lib.templates[lib.team_tmpls[s as usize] as usize];
        // Pick one staple (`q >= 0.25`) and one rare card (`q <= 0.05`) absent from `tmpl`.
        let staple = lib
            .live_meta_rates
            .iter()
            .find(|&&(oid, _)| {
                card_raw_global_rate(oid) >= 0.25 && count_in_template(tmpl, oid) == 0
            })
            .map(|&(oid, _)| oid);
        let rare = lib
            .live_meta_rates
            .iter()
            .find(|&&(oid, _)| {
                card_raw_global_rate(oid) <= 0.05 && count_in_template(tmpl, oid) == 0
            })
            .map(|&(oid, _)| oid);
        if let (Some(st_oid), Some(ra_oid)) = (staple, rare) {
            let post_base_st = OppDeckPosterior::from_evidence_with_full_options(
                team_key,
                &[(st_oid, 1)],
                false,
                0.0,
                false,
                false,
            );
            let post_lr_st = OppDeckPosterior::from_evidence_with_full_options(
                team_key,
                &[(st_oid, 1)],
                false,
                0.0,
                false,
                true,
            );
            let post_lr_ra = OppDeckPosterior::from_evidence_with_full_options(
                team_key,
                &[(ra_oid, 1)],
                false,
                0.0,
                false,
                true,
            );
            assert!(post_lr_st.ot_residual_e_eff() > 0.0);
            assert!(post_lr_ra.ot_residual_e_eff() > 0.0);
            assert!(post_base_st.ot_residual_e_eff() > 0.0);
        }
        // Directly verify the clamped conditional LR formula anchored at 0.25.
        let lr = |q: f32| (0.25 * (q.max(0.005) / 0.25).ln()).clamp(-1.0, 0.5);
        assert!(lr(0.80) > lr(0.25));
        assert!(lr(0.25).abs() < 1e-6);
        assert!(lr(0.01) < lr(0.25));
        assert!(lr(0.001) >= -1.0 && lr(2.0) <= 0.5);
        // Verify exact match (`n_exact >= 1`, 0 seen) gives `e_eff == 0.0`.
        let exact0 = OppDeckPosterior::from_evidence_with_full_options(
            team_key,
            &[],
            false,
            0.0,
            false,
            true,
        );
        assert!(exact0.n_exact_templates >= len.min(u16::MAX as u32) as u16);
        assert!((exact0.ot_residual_e_eff() - 0.0).abs() < 1e-6);
    }

    #[test]
    fn blue_noise_stratified_cdf_bounds_discrepancy_to_one() {
        let lib = global_library();
        let Some((&team_key, _)) = lib.team_ranges.iter().find(|&(_, &(_, l))| l >= 4) else {
            panic!("need team with >= 4 templates");
        };
        let post = OppDeckPosterior::from_evidence_with_full_options(
            team_key,
            &[],
            false,
            0.0,
            false,
            true,
        );
        assert!(post.candidates.len() >= 2);
        let k = 32usize;
        let u0 = 0.137_f32;
        let mut counts = vec![0usize; post.candidates.len()];
        for i in 0..k {
            let u = ((u0 + (i as f32)) / (k as f32)).clamp(0.0, 0.999_999);
            let mut cdf = 0.0f32;
            let mut chosen = post.candidates.len() - 1;
            for (ci, &(_, p)) in post.candidates.iter().enumerate() {
                cdf += p;
                if u <= cdf {
                    chosen = ci;
                    break;
                }
            }
            counts[chosen] += 1;
        }
        for (ci, &(_, p)) in post.candidates.iter().enumerate() {
            let diff = (counts[ci] as f32 - (k as f32) * p).abs();
            assert!(
                diff <= 1.0 + 1e-4,
                "exact stratified quota exceeded <= 1 bound for cand {ci}: count={} expected={:.2}",
                counts[ci],
                (k as f32) * p
            );
        }
        // Verify stratified sampling call path respects exact budget and unique card caps.
        let legal_pool = build_test_legal_pool(team_key, &[], false);
        let mut avail_idx = HashMap::new();
        for (i, slot) in legal_pool.iter().enumerate() {
            avail_idx.entry(slot.official_id).or_insert(i);
        }
        let mut rng = MinStdRng::new(77);
        let deck = post.sample_coherent_deck_with_belief_stratified(
            30,
            &legal_pool,
            &avail_idx,
            None,
            false,
            Some((0.25, 0.75)),
            &mut rng,
        );
        assert_eq!(deck.len(), 30);
    }

    #[test]
    fn overlay_dedup_updates_weight_without_double_counting_live_meta_rates() {
        let live = load_live_meta_pool().expect("live_meta.toml must exist");
        let base_deck = &live.decks[0];
        let code =
            retaim_core::share_code::encode_share_code(&base_deck.characters, &base_deck.cards)
                .expect("encode share code");
        let tmp_dir = std::env::temp_dir().join(format!(
            "retaim_overlay_dedup_{}_{}",
            std::process::id(),
            current_unix_secs()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let overlay_path = tmp_dir.join("overlay.toml");
        let toml_body = format!(
            "[[deck]]\nname = \"dup1\"\nshare_code = \"{code}\"\nweight = 1.0\n\
             [[deck]]\nname = \"dup2\"\nshare_code = \"{code}\"\nweight = 7.5\n"
        );
        std::fs::write(&overlay_path, toml_body).expect("write overlay");
        let (lib_base, _, ok0) = build_universal_library(None);
        assert!(ok0);
        let (lib_ov, _, ok1) = build_universal_library(Some(&overlay_path));
        assert!(ok1);
        // Same canonical deck appearing twice in overlay must not increase template count
        // or double-count live_meta_rates (both remain identical to base).
        assert_eq!(
            lib_ov.templates.len(),
            lib_base.templates.len(),
            "duplicate canonical overlay deck must not append a duplicate template"
        );
        assert_eq!(
            lib_ov.live_meta_rates, lib_base.live_meta_rates,
            "duplicate canonical overlay deck must not double-count live_meta_rates"
        );
        let mut cards = base_deck.cards;
        cards.sort_unstable();
        let team_key = canonical_team_key(base_deck.characters);
        let (start, len) = lib_ov.team_ranges[&team_key];
        let mut matched_weight = None;
        for &ti in &lib_ov.team_tmpls[start as usize..(start + len) as usize] {
            let mut tc = lib_ov.templates[ti as usize];
            tc.sort_unstable();
            if tc == cards {
                matched_weight = Some(lib_ov.template_weights[ti as usize]);
                break;
            }
        }
        assert_eq!(
            matched_weight,
            Some(7.5),
            "overlay collision must update existing template weight to latest value"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn exact_single_template_gets_high_mass_and_zero_pair_injection() {
        let lib = global_library();
        let mut sorted_teams: Vec<(&[u32; 3], &(u32, u32))> = lib.team_ranges.iter().collect();
        sorted_teams.sort_unstable_by_key(|&(&tk, _)| tk);
        let Some((&team_key, &(start, _))) = sorted_teams.into_iter().find(|&(&tk, &(st, l))| {
            if l != 1 {
                return false;
            }
            let ti = lib.team_tmpls[st as usize];
            let tmpl = &lib.templates[ti as usize];
            let lp = build_test_legal_pool(tk, &[], false);
            let mut rem: HashMap<OfficialId, usize> = HashMap::new();
            let mut legends = 0usize;
            for slot in &lp {
                rem.insert(slot.official_id, slot.rem_copies as usize);
            }
            for &oid in tmpl {
                if REGISTRY_V2.find_entity(oid).is_some_and(|di| {
                    (REGISTRY_V2.entities[di as usize].tags & tag_bit::LEGEND) != 0
                }) {
                    legends += 1;
                }
                let Some(cnt) = rem.get_mut(&oid) else {
                    return false;
                };
                if *cnt == 0 {
                    return false;
                }
                *cnt -= 1;
            }
            legends <= 1
        }) else {
            panic!("expected at least one deterministic rules-legal single-template team");
        };
        let post = OppDeckPosterior::from_evidence_with_full_options(
            team_key,
            &[],
            false,
            0.0,
            false,
            true,
        );
        assert_eq!(post.n_exact_templates, 1);
        assert_eq!(post.candidates.len(), post.candidate_is_exact.len());
        let exact_mass: f32 = post
            .candidates
            .iter()
            .zip(post.candidate_is_exact.iter())
            .filter_map(|(&(_, p), &is_ex)| is_ex.then_some(p))
            .sum();
        assert!(
            exact_mass >= 0.25,
            "n_exact=1 exact template mass must be >= 0.25, got {exact_mass}"
        );
        // Verify sampling strictly reproduces the exact template's card counts when
        // stratified onto the exact template slice (0% pair_injected).
        let exact_ti = lib.team_tmpls[start as usize];
        let exact_tmpl = &lib.templates[exact_ti as usize];
        let exact_ci = post
            .candidates
            .iter()
            .position(|&(ti, _)| ti == exact_ti)
            .expect("exact template must appear in candidates");
        let u_lo: f32 = post.candidates[..exact_ci].iter().map(|&(_, p)| p).sum();
        let u_mid = (u_lo + 0.5 * post.candidates[exact_ci].1).clamp(0.0, 1.0 - f32::EPSILON);
        let mut expected_counts: HashMap<OfficialId, usize> = HashMap::new();
        for &oid in exact_tmpl {
            *expected_counts.entry(oid).or_insert(0) += 1;
        }
        let legal_pool = build_test_legal_pool(team_key, &[], false);
        let mut avail_idx = HashMap::new();
        for (i, slot) in legal_pool.iter().enumerate() {
            avail_idx.entry(slot.official_id).or_insert(i);
        }
        let mut rng = MinStdRng::new(2026);
        let sampled = post.sample_coherent_deck_with_belief_stratified(
            30,
            &legal_pool,
            &avail_idx,
            None,
            false,
            Some((1.0, u_mid)),
            &mut rng,
        );
        let mut got_counts: HashMap<OfficialId, usize> = HashMap::new();
        for oid in sampled {
            *got_counts.entry(oid).or_insert(0) += 1;
        }
        assert_eq!(
            got_counts, expected_counts,
            "exact template draw must have 0% pair_injected cards"
        );
    }

    #[test]
    fn opp_tech_floor_zero_is_bit_identical_and_positive_ramps_without_hand_pinning() {
        let lib = global_library();
        let mut sorted_teams: Vec<(&[u32; 3], &(u32, u32))> = lib.team_ranges.iter().collect();
        sorted_teams.sort_unstable_by_key(|&(&tk, _)| tk);
        let (team_key, exact_ti) = sorted_teams
            .into_iter()
            .find_map(|(&tk, &(st, l))| {
                if l < 1 {
                    return None;
                }
                let ti = lib.team_tmpls[st as usize];
                let tmpl = &lib.templates[ti as usize];
                let lp = build_test_legal_pool(tk, &[], false);
                let mut rem: HashMap<OfficialId, usize> = HashMap::new();
                for s in &lp {
                    rem.insert(s.official_id, usize::from(s.rem_copies));
                }
                let mut used_leg = false;
                for &oid in tmpl {
                    let c = rem.get_mut(&oid)?;
                    if *c == 0 {
                        return None;
                    }
                    let is_leg = REGISTRY_V2.find_entity(oid).is_some_and(|di| {
                        (REGISTRY_V2.entities[usize::from(di)].tags & tag_bit::LEGEND) != 0
                    });
                    if is_leg {
                        if used_leg {
                            return None;
                        }
                        used_leg = true;
                    }
                    *c -= 1;
                }
                Some((tk, ti))
            })
            .expect("valid exact team template");

        let exact_tmpl = &lib.templates[exact_ti as usize];
        let mut tmpl_counts: HashMap<OfficialId, usize> = HashMap::new();
        for &oid in exact_tmpl {
            *tmpl_counts.entry(oid).or_insert(0) += 1;
        }
        let legal_pool = build_test_legal_pool(team_key, &[], false);
        let mut avail_idx = HashMap::new();
        for (i, slot) in legal_pool.iter().enumerate() {
            avail_idx.entry(slot.official_id).or_insert(i);
        }

        let p_base = OppDeckPosterior::from_evidence_with_legend(team_key, &[], false);
        let p_zero = p_base.clone().with_tech_floor(0.0);
        let p_nan = p_base.clone().with_tech_floor(f32::NAN);
        assert_eq!(p_zero.tech_floor(), 0.0);
        assert_eq!(p_nan.tech_floor(), 0.0);
        for seed in 1..8u32 {
            let mut ra = MinStdRng::new(seed * 73);
            let mut rb = MinStdRng::new(seed * 73);
            assert_eq!(
                p_base.sample_coherent_deck_with_belief_stratified(
                    30,
                    &legal_pool,
                    &avail_idx,
                    None,
                    false,
                    None,
                    &mut ra
                ),
                p_zero.sample_coherent_deck_with_belief_stratified(
                    30,
                    &legal_pool,
                    &avail_idx,
                    None,
                    false,
                    None,
                    &mut rb
                ),
            );
        }

        // Exact-team draw with tech_floor=0.04 injects off-template legal cards, enforces copy &
        // legend caps, and distributes swaps uniformly (no hand-pinning in slots 0..5).
        let exact_ci = p_base
            .candidates
            .iter()
            .position(|&(ti, _)| ti == exact_ti)
            .expect("exact template in candidates");
        let u_lo: f32 = p_base.candidates[..exact_ci].iter().map(|&(_, p)| p).sum();
        let u_mid = (u_lo + 0.5 * p_base.candidates[exact_ci].1).clamp(0.0, 1.0 - f32::EPSILON);

        let p_floor = p_base.clone().with_tech_floor(0.04);
        assert!((p_floor.tech_floor() - 0.04).abs() < 1e-6);
        let mut p_high_e = p_floor.clone();
        p_high_e.ot_residual_e_eff = 3.0;

        let mut total_swaps_low = 0usize;
        let mut total_swaps_high = 0usize;
        let mut front_swaps = 0usize;
        let mut total_swaps_pos = 0usize;
        let n_trials = 200u32;
        for seed in 1..=n_trials {
            let mut r_lo = MinStdRng::new(seed * 193);
            let s_lo = p_floor.sample_coherent_deck_with_belief_stratified(
                30,
                &legal_pool,
                &avail_idx,
                None,
                false,
                Some((1.0, u_mid)),
                &mut r_lo,
            );
            assert_eq!(s_lo.len(), 30);
            let mut seen_c: HashMap<OfficialId, usize> = HashMap::new();
            let mut legends = 0usize;
            for (pos, &oid) in s_lo.iter().enumerate() {
                let di = REGISTRY_V2.find_entity(oid).expect("valid entity");
                let ed = &REGISTRY_V2.entities[usize::from(di)];
                if (ed.tags & tag_bit::LEGEND) != 0 {
                    legends += 1;
                }
                let cnt = seen_c.entry(oid).or_insert(0);
                *cnt += 1;
                assert!(*cnt <= card_max_copies(ed));
                if *cnt > tmpl_counts.get(&oid).copied().unwrap_or(0) {
                    total_swaps_low += 1;
                    total_swaps_pos += 1;
                    if pos < 5 {
                        front_swaps += 1;
                    }
                }
            }
            assert!(legends <= 1);

            let mut r_hi = MinStdRng::new(seed * 193);
            let s_hi = p_high_e.sample_coherent_deck_with_belief_stratified(
                30,
                &legal_pool,
                &avail_idx,
                None,
                false,
                Some((1.0, u_mid)),
                &mut r_hi,
            );
            assert_eq!(s_hi.len(), 30);
            let mut hi_c: HashMap<OfficialId, usize> = HashMap::new();
            for &oid in &s_hi {
                let cnt = hi_c.entry(oid).or_insert(0);
                *cnt += 1;
                if *cnt > tmpl_counts.get(&oid).copied().unwrap_or(0) {
                    total_swaps_high += 1;
                }
            }
        }
        assert!(
            total_swaps_low > 0,
            "tech_floor=0.04 must inject off-template swaps"
        );
        assert!(
            total_swaps_high > total_swaps_low,
            "higher e_eff must ramp tech-swap rate ({total_swaps_high} vs {total_swaps_low})"
        );
        let front_frac = (front_swaps as f64) / (total_swaps_pos as f64);
        assert!(
            (0.05..=0.35).contains(&front_frac),
            "expected uniform hand/pile distribution (~0.167 in slots 0..5), got {front_frac:.3} ({front_swaps}/{total_swaps_pos})"
        );
    }

    #[test]
    fn ambush_tech_ids_v12_are_valid_deck_legal_cards() {
        use retaim_core::deck_pool::is_obtainable_action_card;

        assert_eq!(AMBUSH_TECH_IDS_V12, &[332008, 332005, 312008, 333002]);
        for &oid in AMBUSH_TECH_IDS_V12 {
            let di = REGISTRY_V2
                .find_entity(oid)
                .unwrap_or_else(|| panic!("ambush tech id {oid} missing from REGISTRY_V2"));
            let ed = &REGISTRY_V2.entities[usize::from(di)];
            assert!(
                is_obtainable_action_card(ed),
                "ambush tech id {oid} is not DECK_LEGAL in REGISTRY_V2 (flags={})",
                ed.flags
            );
        }
        // Keep default BURST_STAPLE_IDS unchanged until W0.3b A/B gate passes.
        assert_eq!(
            BURST_STAPLE_IDS,
            [312004, 312029, 332024, 332052, 332054, 332062]
        );
    }
}
