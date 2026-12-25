// SPDX-License-Identifier: AGPL-3.0-or-later
//! Emit static facts for the optional identity-prior experiment, never game state.
use retaim_core::{
    REGISTRY_V2 as REG,
    v2::{
        defs::{BuiltinSkill, ent_flag, skill_flag},
        generated::{
            meta::UPSTREAM_COMMIT,
            vocab::{CHAR_VOCAB_ID, ENTITY_VOCAB_ID, SKILL_VOCAB_ID, VOCAB_HASH, VOCAB_SIZE},
        },
        types::{RecreateBehavior, TriggerOn, VarConfig},
    },
};
use serde_json::{Value, json};

fn variables(configs: &[VarConfig], visible: u8) -> Vec<Value> {
    configs
        .iter()
        .map(|v| {
            let (mode, append) = match v.recreate {
                RecreateBehavior::Default => ("default", None),
                RecreateBehavior::Overwrite => ("overwrite", None),
                RecreateBehavior::Keep => ("keep", None),
                RecreateBehavior::TakeMax => ("takeMax", None),
                RecreateBehavior::Append { limit, value } => ("append", Some([value, limit])),
            };
            json!({"name":REG.var_names[v.var_id as usize], "visible_slot":v.var_id==visible,
            "initial":v.initial,"bounds":[v.lower,v.upper],"refresh":mode,"append":append})
        })
        .collect()
}

fn skills(indices: &[u16]) -> Vec<Value> {
    indices.iter().map(|&idx| {
        let s=&REG.skills[idx as usize];
        let cleanup=matches!(s.builtin,BuiltinSkill::DisposeOnMasterDefeated|BuiltinSkill::RoundEndCleanup{..});
        let event=match s.trigger_on {
            TriggerOn::OnCustomEvent | TriggerOn::OnCustomEventInline | TriggerOn::Initiative => None,
            t if !cleanup => Some(format!("{t:?}")),
            _=>None,
        };
        json!({"id":s.official_id,"row":SKILL_VOCAB_ID[idx as usize],
            "kind":format!("{:?}",s.skill_kind),"event":event,
            "detail":format!("{:?}",s.detailed_event),"scope":format!("{:?}",s.listen_to),
            "hand":s.flags & skill_flag::ENABLE_HAND!=0,"pile":s.flags & skill_flag::ENABLE_PILE!=0,
            "initiative":s.init_cfg.map(|c|json!({"called":c.hidden,"cost":c.required_cost.counts,
              "fast":c.should_fast,"energy":c.gain_energy,"charged":c.always_charged,"plunging":c.always_plunging}))})
    }).collect()
}

fn main() {
    let mut defs = Vec::new();
    for (c, row) in REG.characters.iter().zip(CHAR_VOCAB_ID.iter()) {
        defs.push(
            json!({"id":c.official_id,"row":row,"kind":"Character","tags":format!("{:x}",c.tags),
            "skills":skills(c.all_skills),"variables":variables(c.var_configs,c.special_energy_var),
            "special_energy":c.special_energy_var!=u8::MAX,"lunar":c.enabled_lunar_mask,
            "nightsoul":c.associated_nightsoul_def!=u16::MAX}),
        );
    }
    for (e, row) in REG.entities.iter().zip(ENTITY_VOCAB_ID.iter()) {
        defs.push(json!({"id":e.official_id,"row":row,"kind":format!("{:?}",e.kind),"tags":format!("{:x}",e.tags),
            "skills":skills(e.skills),"variables":variables(e.var_configs,e.visible_var),
            "dispose_zero":e.flags & ent_flag::DISPOSE_USAGE_ZERO!=0,
            "dispose_defeat":e.flags & ent_flag::DISPOSE_MASTER_DEFEATED!=0,
            "deck_legal":e.flags & ent_flag::DECK_LEGAL!=0,"obtainable":e.flags & ent_flag::OBTAINABLE!=0,
            "target_bank":e.target_bank}));
    }
    println!(
        "{}",
        json!({"source":UPSTREAM_COMMIT,"vocab_hash":format!("{VOCAB_HASH:#018x}"),
                         "vocab_size":VOCAB_SIZE,"definitions":defs})
    );
}
