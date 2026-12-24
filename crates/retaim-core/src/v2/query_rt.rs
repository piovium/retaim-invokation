// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation query runtime primitives supporting all 29 SExpr operators
// across all 391 unique `$` queries in GI v7.3.0.

use super::defs::*;
use super::state::*;
use super::types::*;

/// Complete entity lookup result for any `Uid` (live OR same-turn `removed_entities`).
#[derive(Clone, Copy, Debug)]
pub struct EntityInfo {
    pub uid: Uid,
    pub area: EntityArea,
    pub def_idx: DefIdx,
    pub kind: EntityKind,
    pub tags: u128,
    pub alive: bool,
    pub not_initial: bool,
    pub entry_status: EntryStatusKind,
}

/// Look up any `Uid` across both players' live zones and `removed_entities`.
/// Scans on-stage zones + hands + attachments of BOTH players before either player's pile
/// or `removed_entities`, avoiding 30-card pile scans on hot on-stage lookups.
pub fn find_entity_info(reg: &RegistryV2, state: &GameStateV2, uid: Uid) -> Option<EntityInfo> {
    if uid.is_none() {
        return None;
    }
    for who in 0..2u8 {
        let p = &state.players[who as usize];
        for ch in &p.characters {
            if ch.uid == uid {
                let cdef = &reg.characters[ch.def_idx as usize];
                return Some(EntityInfo {
                    uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                    def_idx: ch.def_idx,
                    kind: EntityKind::Character,
                    tags: cdef.tags,
                    alive: ch.alive,
                    not_initial: false,
                    entry_status: ch.entry_status,
                });
            }
            for ce in ch.entities.iter() {
                if ce.uid == uid {
                    let edef = &reg.entities[ce.def_idx as usize];
                    return Some(EntityInfo {
                        uid,
                        area: EntityArea {
                            who,
                            kind: AreaKind::Characters,
                            host_uid: ch.uid,
                        },
                        def_idx: ce.def_idx,
                        kind: edef.kind,
                        tags: edef.tags,
                        alive: ch.alive,
                        not_initial: false,
                        entry_status: ce.entry_status,
                    });
                }
            }
        }
        for cs in p.combat_statuses.iter() {
            if cs.uid == uid {
                let edef = &reg.entities[cs.def_idx as usize];
                return Some(EntityInfo {
                    uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::CombatStatuses,
                        host_uid: Uid::NONE,
                    },
                    def_idx: cs.def_idx,
                    kind: edef.kind,
                    tags: edef.tags,
                    alive: true,
                    not_initial: false,
                    entry_status: cs.entry_status,
                });
            }
        }
        for sm in p.summons.iter() {
            if sm.uid == uid {
                let edef = &reg.entities[sm.def_idx as usize];
                return Some(EntityInfo {
                    uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::Summons,
                        host_uid: Uid::NONE,
                    },
                    def_idx: sm.def_idx,
                    kind: edef.kind,
                    tags: edef.tags,
                    alive: true,
                    not_initial: false,
                    entry_status: sm.entry_status,
                });
            }
        }
        for sp in p.supports.iter() {
            if sp.uid == uid {
                let edef = &reg.entities[sp.def_idx as usize];
                return Some(EntityInfo {
                    uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::Supports,
                        host_uid: Uid::NONE,
                    },
                    def_idx: sp.def_idx,
                    kind: edef.kind,
                    tags: edef.tags,
                    alive: true,
                    not_initial: false,
                    entry_status: sp.entry_status,
                });
            }
        }
        for hc in p.hands.iter() {
            if hc.uid == uid {
                let edef = &reg.entities[hc.def_idx as usize];
                return Some(EntityInfo {
                    uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::Hands,
                        host_uid: Uid::NONE,
                    },
                    def_idx: hc.def_idx,
                    kind: edef.kind,
                    tags: edef.tags,
                    alive: true,
                    not_initial: hc.not_initial,
                    entry_status: hc.entry_status,
                });
            }
        }
        for att in p.attachments.iter() {
            if att.uid == uid {
                let edef = &reg.entities[att.def_idx as usize];
                let host_kind = if p.hands.iter().any(|c| c.uid == att.host_uid) {
                    AreaKind::Hands
                } else if p.pile.iter().any(|c| c.uid == att.host_uid) {
                    AreaKind::Pile
                } else {
                    AreaKind::RemovedEntities
                };
                return Some(EntityInfo {
                    uid,
                    area: EntityArea {
                        who,
                        kind: host_kind,
                        host_uid: att.host_uid,
                    },
                    def_idx: att.def_idx,
                    kind: EntityKind::Attachment,
                    tags: edef.tags,
                    alive: true,
                    not_initial: false,
                    entry_status: att.entry_status,
                });
            }
        }
    }
    // Cold pass: draw piles and same-turn removed entities.
    for who in 0..2u8 {
        let p = &state.players[who as usize];
        for pc in p.pile.iter() {
            if pc.uid == uid {
                let edef = &reg.entities[pc.def_idx as usize];
                return Some(EntityInfo {
                    uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::Pile,
                        host_uid: Uid::NONE,
                    },
                    def_idx: pc.def_idx,
                    kind: edef.kind,
                    tags: edef.tags,
                    alive: true,
                    not_initial: pc.not_initial,
                    entry_status: pc.entry_status,
                });
            }
        }
        for rem in p.removed_entities.iter() {
            if rem.uid == uid {
                let edef = &reg.entities[rem.def_idx as usize];
                return Some(EntityInfo {
                    uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::RemovedEntities,
                        host_uid: Uid::NONE,
                    },
                    def_idx: rem.def_idx,
                    kind: edef.kind,
                    tags: edef.tags,
                    alive: false,
                    not_initial: rem.not_initial,
                    entry_status: rem.entry_status,
                });
            }
        }
    }
    None
}

/// Exact upstream `getAllEntitiesImpl` traversal order (`packages/core/src/utils.ts`):
/// 1. Defeated chars & their entities (`[current_turn, flip]`, cyclic from active)
/// 2. Per player (`[current_turn, flip]`):
///    - Active char & its entities
///    - `combatStatuses`
///    - Standby living chars & their entities (cyclic after active)
///    - `summons`, `supports`, `hands` (+ attachments), reversed `pile` (+ attachments)
pub fn for_each_live_entity(state: &GameStateV2, mut visit: impl FnMut(Uid, EntityArea)) {
    let first = state.current_turn & 1;
    let sides = [first, first ^ 1];

    // 1. Defeated characters and their entities
    for who in sides {
        let p = &state.players[who as usize];
        let act = p.active_slot().unwrap_or(0);
        for off in 0..MAX_CHARS {
            let idx = (act + off) % MAX_CHARS;
            let ch = &p.characters[idx];
            if !ch.alive && ch.uid.is_some() {
                visit(
                    ch.uid,
                    EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                );
                for ce in ch.entities.iter() {
                    visit(
                        ce.uid,
                        EntityArea {
                            who,
                            kind: AreaKind::Characters,
                            host_uid: ch.uid,
                        },
                    );
                }
            }
        }
    }

    // 2. Living zones per player
    for who in sides {
        let p = &state.players[who as usize];
        let act = p.active_slot().unwrap_or(0);
        // Active char + its entities
        let act_ch = &p.characters[act];
        if act_ch.alive && act_ch.uid.is_some() {
            visit(
                act_ch.uid,
                EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: Uid::NONE,
                },
            );
            for ce in act_ch.entities.iter() {
                visit(
                    ce.uid,
                    EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: act_ch.uid,
                    },
                );
            }
        }
        // Combat statuses sit BETWEEN active char and standby chars!
        for cs in p.combat_statuses.iter() {
            visit(
                cs.uid,
                EntityArea {
                    who,
                    kind: AreaKind::CombatStatuses,
                    host_uid: Uid::NONE,
                },
            );
        }
        // Standby living characters + their entities
        for off in 1..MAX_CHARS {
            let idx = (act + off) % MAX_CHARS;
            let ch = &p.characters[idx];
            if ch.alive && ch.uid.is_some() {
                visit(
                    ch.uid,
                    EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                );
                for ce in ch.entities.iter() {
                    visit(
                        ce.uid,
                        EntityArea {
                            who,
                            kind: AreaKind::Characters,
                            host_uid: ch.uid,
                        },
                    );
                }
            }
        }
        for sm in p.summons.iter() {
            visit(
                sm.uid,
                EntityArea {
                    who,
                    kind: AreaKind::Summons,
                    host_uid: Uid::NONE,
                },
            );
        }
        for sp in p.supports.iter() {
            visit(
                sp.uid,
                EntityArea {
                    who,
                    kind: AreaKind::Supports,
                    host_uid: Uid::NONE,
                },
            );
        }
        for hc in p.hands.iter() {
            visit(
                hc.uid,
                EntityArea {
                    who,
                    kind: AreaKind::Hands,
                    host_uid: Uid::NONE,
                },
            );
            if !p.attachments.is_empty() {
                for att in p.attachments.iter() {
                    if att.host_uid == hc.uid {
                        visit(
                            att.uid,
                            EntityArea {
                                who,
                                kind: AreaKind::Hands,
                                host_uid: hc.uid,
                            },
                        );
                    }
                }
            }
        }
        // Pile is visited IN REVERSE ORDER (top of pile first in upstream `pile.toReversed()`).
        for pc in p.pile.as_slice().iter().rev() {
            visit(
                pc.uid,
                EntityArea {
                    who,
                    kind: AreaKind::Pile,
                    host_uid: Uid::NONE,
                },
            );
            if !p.attachments.is_empty() {
                for att in p.attachments.iter() {
                    if att.host_uid == pc.uid {
                        visit(
                            att.uid,
                            EntityArea {
                                who,
                                kind: AreaKind::Pile,
                                host_uid: pc.uid,
                            },
                        );
                    }
                }
            }
        }
    }
}

/// Single-pass O(N) live entity visitor yielding `EntityInfo` directly in exact upstream
/// `getAllEntitiesImpl` traversal order — eliminates inner `find_entity_info` O(N²) scans
/// across all 391 compiled `$` queries.
#[inline]
pub fn for_each_live_entity_info(
    reg: &RegistryV2,
    state: &GameStateV2,
    mut visit: impl FnMut(EntityInfo),
) {
    let first = state.current_turn & 1;
    let sides = [first, first ^ 1];

    // 1. Defeated characters and their entities
    for who in sides {
        let p = &state.players[who as usize];
        let act = p.active_slot().unwrap_or(0);
        for off in 0..MAX_CHARS {
            let idx = (act + off) % MAX_CHARS;
            let ch = &p.characters[idx];
            if !ch.alive && ch.uid.is_some() {
                let cdef = &reg.characters[ch.def_idx as usize];
                visit(EntityInfo {
                    uid: ch.uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                    def_idx: ch.def_idx,
                    kind: EntityKind::Character,
                    tags: cdef.tags,
                    alive: false,
                    not_initial: false,
                    entry_status: ch.entry_status,
                });
                for ce in ch.entities.iter() {
                    let edef = &reg.entities[ce.def_idx as usize];
                    visit(EntityInfo {
                        uid: ce.uid,
                        area: EntityArea {
                            who,
                            kind: AreaKind::Characters,
                            host_uid: ch.uid,
                        },
                        def_idx: ce.def_idx,
                        kind: edef.kind,
                        tags: edef.tags,
                        alive: false,
                        not_initial: false,
                        entry_status: ce.entry_status,
                    });
                }
            }
        }
    }

    // 2. Living zones per player
    for who in sides {
        let p = &state.players[who as usize];
        let act = p.active_slot().unwrap_or(0);
        // Active char + its entities
        let act_ch = &p.characters[act];
        if act_ch.alive && act_ch.uid.is_some() {
            let cdef = &reg.characters[act_ch.def_idx as usize];
            visit(EntityInfo {
                uid: act_ch.uid,
                area: EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: Uid::NONE,
                },
                def_idx: act_ch.def_idx,
                kind: EntityKind::Character,
                tags: cdef.tags,
                alive: true,
                not_initial: false,
                entry_status: act_ch.entry_status,
            });
            for ce in act_ch.entities.iter() {
                let edef = &reg.entities[ce.def_idx as usize];
                visit(EntityInfo {
                    uid: ce.uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: act_ch.uid,
                    },
                    def_idx: ce.def_idx,
                    kind: edef.kind,
                    tags: edef.tags,
                    alive: true,
                    not_initial: false,
                    entry_status: ce.entry_status,
                });
            }
        }
        // Combat statuses sit BETWEEN active char and standby chars!
        for cs in p.combat_statuses.iter() {
            let edef = &reg.entities[cs.def_idx as usize];
            visit(EntityInfo {
                uid: cs.uid,
                area: EntityArea {
                    who,
                    kind: AreaKind::CombatStatuses,
                    host_uid: Uid::NONE,
                },
                def_idx: cs.def_idx,
                kind: edef.kind,
                tags: edef.tags,
                alive: true,
                not_initial: false,
                entry_status: cs.entry_status,
            });
        }
        // Standby living characters + their entities
        for off in 1..MAX_CHARS {
            let idx = (act + off) % MAX_CHARS;
            let ch = &p.characters[idx];
            if ch.alive && ch.uid.is_some() {
                let cdef = &reg.characters[ch.def_idx as usize];
                visit(EntityInfo {
                    uid: ch.uid,
                    area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                    def_idx: ch.def_idx,
                    kind: EntityKind::Character,
                    tags: cdef.tags,
                    alive: true,
                    not_initial: false,
                    entry_status: ch.entry_status,
                });
                for ce in ch.entities.iter() {
                    let edef = &reg.entities[ce.def_idx as usize];
                    visit(EntityInfo {
                        uid: ce.uid,
                        area: EntityArea {
                            who,
                            kind: AreaKind::Characters,
                            host_uid: ch.uid,
                        },
                        def_idx: ce.def_idx,
                        kind: edef.kind,
                        tags: edef.tags,
                        alive: true,
                        not_initial: false,
                        entry_status: ce.entry_status,
                    });
                }
            }
        }
        for sm in p.summons.iter() {
            let edef = &reg.entities[sm.def_idx as usize];
            visit(EntityInfo {
                uid: sm.uid,
                area: EntityArea {
                    who,
                    kind: AreaKind::Summons,
                    host_uid: Uid::NONE,
                },
                def_idx: sm.def_idx,
                kind: edef.kind,
                tags: edef.tags,
                alive: true,
                not_initial: false,
                entry_status: sm.entry_status,
            });
        }
        for sp in p.supports.iter() {
            let edef = &reg.entities[sp.def_idx as usize];
            visit(EntityInfo {
                uid: sp.uid,
                area: EntityArea {
                    who,
                    kind: AreaKind::Supports,
                    host_uid: Uid::NONE,
                },
                def_idx: sp.def_idx,
                kind: edef.kind,
                tags: edef.tags,
                alive: true,
                not_initial: false,
                entry_status: sp.entry_status,
            });
        }
        for hc in p.hands.iter() {
            let edef = &reg.entities[hc.def_idx as usize];
            visit(EntityInfo {
                uid: hc.uid,
                area: EntityArea {
                    who,
                    kind: AreaKind::Hands,
                    host_uid: Uid::NONE,
                },
                def_idx: hc.def_idx,
                kind: edef.kind,
                tags: edef.tags,
                alive: true,
                not_initial: hc.not_initial,
                entry_status: hc.entry_status,
            });
            if !p.attachments.is_empty() {
                for att in p.attachments.iter() {
                    if att.host_uid == hc.uid {
                        let aedef = &reg.entities[att.def_idx as usize];
                        visit(EntityInfo {
                            uid: att.uid,
                            area: EntityArea {
                                who,
                                kind: AreaKind::Hands,
                                host_uid: hc.uid,
                            },
                            def_idx: att.def_idx,
                            kind: EntityKind::Attachment,
                            tags: aedef.tags,
                            alive: true,
                            not_initial: false,
                            entry_status: att.entry_status,
                        });
                    }
                }
            }
        }
        for pc in p.pile.as_slice().iter().rev() {
            let edef = &reg.entities[pc.def_idx as usize];
            visit(EntityInfo {
                uid: pc.uid,
                area: EntityArea {
                    who,
                    kind: AreaKind::Pile,
                    host_uid: Uid::NONE,
                },
                def_idx: pc.def_idx,
                kind: edef.kind,
                tags: edef.tags,
                alive: true,
                not_initial: pc.not_initial,
                entry_status: pc.entry_status,
            });
            if !p.attachments.is_empty() {
                for att in p.attachments.iter() {
                    if att.host_uid == pc.uid {
                        let aedef = &reg.entities[att.def_idx as usize];
                        visit(EntityInfo {
                            uid: att.uid,
                            area: EntityArea {
                                who,
                                kind: AreaKind::Pile,
                                host_uid: pc.uid,
                            },
                            def_idx: att.def_idx,
                            kind: EntityKind::Attachment,
                            tags: aedef.tags,
                            alive: true,
                            not_initial: false,
                            entry_status: att.entry_status,
                        });
                    }
                }
            }
        }
    }
}

/// Check upstream `CharacterBase::satisfyPosition` (`active | standby | prev | next`).
pub fn satisfy_char_position(p: &PlayerStateV2, uid: Uid, pos: u8) -> bool {
    let Some(slot) = p.characters.iter().position(|c| c.uid == uid) else {
        return false;
    };
    let Some(act) = p.active_slot() else {
        return false;
    };
    match pos {
        0 => slot == act,                                        // active
        1 => slot != act && p.characters[slot].alive,            // standby
        2 => prev_alive_slot(p, act).is_some_and(|s| s == slot), // prev
        3 => next_alive_slot(p, act).is_some_and(|s| s == slot), // next
        _ => false,
    }
}

#[inline]
pub fn next_alive_slot(p: &PlayerStateV2, from_slot: usize) -> Option<usize> {
    for off in 1..MAX_CHARS {
        let s = (from_slot + off) % MAX_CHARS;
        if p.characters[s].alive {
            return Some(s);
        }
    }
    None
}

#[inline]
pub fn prev_alive_slot(p: &PlayerStateV2, from_slot: usize) -> Option<usize> {
    for off in 1..MAX_CHARS {
        let s = (from_slot + MAX_CHARS - off) % MAX_CHARS;
        if p.characters[s].alive {
            return Some(s);
        }
    }
    None
}

/// Upstream `recentOppFrom(src_uid)` (`packages/core/src/query/runtime.ts:622-662`):
/// circular slot distance with `[(ch[0], len), (ch[0], 0), (ch[1], 1), (ch[2], 2)]` tie-breaking.
pub fn recent_opp_from(state: &GameStateV2, src_uid: Uid) -> EntityList {
    let mut out = EntityList::new();
    let mut src_who = 0u8;
    let mut src_slot = 0usize;
    let mut found = false;
    for who in 0..2u8 {
        if let Some(s) = state.players[who as usize]
            .characters
            .iter()
            .position(|c| c.uid == src_uid)
        {
            src_who = who;
            src_slot = s;
            found = true;
            break;
        }
    }
    if !found {
        return out;
    }
    let opp = &state.players[(src_who ^ 1) as usize];
    let cands: [(usize, usize); 4] = [(0, MAX_CHARS), (0, 0), (1, 1), (2, 2)];
    let mut best_dist = usize::MAX;
    let mut best_uid = Uid::NONE;
    for &(slot, pos) in &cands {
        let ch = &opp.characters[slot];
        if ch.alive {
            let d = pos.abs_diff(src_slot);
            if d < best_dist {
                best_dist = d;
                best_uid = ch.uid;
            }
        }
    }
    if best_uid.is_some() {
        out.push(best_uid);
    }
    out
}

/// Set union preserving canonical default entity order.
pub fn list_union(state: &GameStateV2, a: &EntityList, b: &EntityList) -> EntityList {
    let mut out = EntityList::new();
    for_each_live_entity(state, |uid, _| {
        if a.as_slice().contains(&uid) || b.as_slice().contains(&uid) {
            out.push(uid);
        }
    });
    out
}

/// Set intersection preserving canonical order.
pub fn list_intersection(a: &EntityList, b: &EntityList) -> EntityList {
    let mut out = EntityList::new();
    for &u in a.iter() {
        if b.as_slice().contains(&u) {
            out.push(u);
        }
    }
    out
}

/// Set difference `a \ b` preserving canonical order.
pub fn list_exclude(a: &EntityList, b: &EntityList) -> EntityList {
    let mut out = EntityList::new();
    for &u in a.iter() {
        if !b.as_slice().contains(&u) {
            out.push(u);
        }
    }
    out
}
