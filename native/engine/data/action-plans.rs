// 由 scripts/native/engine/rules-package.ts 从 TS 动作定义生成，请勿手改。
use super::{Aim, CommandKind, Plan, Skip, Step};
pub(super) const MOVE: Plan = Plan::new("move", CommandKind::Move, const { &[Step::new("point")] });
pub(super) const SHATTER: Plan = Plan::new("shatter", CommandKind::Shatter, const { &[Step::target("enemy", "targetId", false)] });
pub(super) const FINISH: Plan = Plan::new("finish", CommandKind::FinishMode, &[]);
pub(super) const CHARGE_MOVE: Plan = Plan { mode: Some("move"), ..Plan::new("charge-move", CommandKind::Charge, &[]) };
pub(super) const CHARGE_ATTACK: Plan = Plan { mode: Some("attack"), ..Plan::new("charge-attack", CommandKind::Charge, &[]) };
pub(super) const CARD_DEPLOY: &[Plan] = &[Plan { charge: Some(false), ..Plan::new("deploy", CommandKind::Deploy, const { &[Step::new("point")] }) }];
pub(super) const CARD_CHARGE: &[Plan] = &[Plan { charge: Some(false), ..Plan::new("deploy", CommandKind::Deploy, const { &[Step::new("point")] }) }, Plan { charge: Some(true), ..Plan::new("deploy-charge", CommandKind::Deploy, const { &[Step::new("point")] }) }];
pub(super) const CARD_AURA: &[Plan] = &[Plan::new("activate-aura", CommandKind::ActivateAura, &[])];
pub(super) const CARD_WEAPON: &[Plan] = &[Plan::new("equip", CommandKind::Equip, const { &[Step::target("friend", "targetId", true)] })];
pub(super) const CARD_ENCHANT: &[Plan] = &[Plan::new("cast", CommandKind::Cast, const { &[Step::target("friend", "targetId", true)] })];
pub(super) const TURN: &[Plan] = &[
    Plan::new("begin", CommandKind::Begin, &[]),
    Plan::new("end", CommandKind::End, &[]),
    Plan::new("skip-synthesis", CommandKind::SkipSynthesis, &[]),
    Plan { ultimate: Some(false), ..Plan::new("summon", CommandKind::Summon, &[]) },
    Plan { ultimate: Some(true), ..Plan::new("summon", CommandKind::Summon, &[]) },
];
pub(super) fn attacks(signed: bool, healing: bool, path: bool) -> &'static [Plan] {
    match (signed, healing, path) {
        (false, false, false) => const { &[Plan::new("attack", CommandKind::Attack, const { &[Step::target("any", "targetId", false)] })] },
        (false, false, true) => const { &[Plan::new("attack", CommandKind::Attack, const { &[Step::target("any", "targetId", false)] }), Plan { mode: Some("damage"), aim: Aim::Path, ..Plan::new("attack-path", CommandKind::Attack, const { &[Step::new("path")] }) }] },
        (false, true, false) => const { &[Plan::new("attack", CommandKind::Attack, const { &[Step::target("any", "targetId", false)] }), Plan { mode: Some("heal"), aim: Aim::Source, ..Plan::new("self-heal", CommandKind::Attack, &[]) }] },
        (false, true, true) => const { &[Plan::new("attack", CommandKind::Attack, const { &[Step::target("any", "targetId", false)] }), Plan { mode: Some("heal"), aim: Aim::Source, ..Plan::new("self-heal", CommandKind::Attack, &[]) }, Plan { mode: Some("damage"), aim: Aim::Path, ..Plan::new("attack-path", CommandKind::Attack, const { &[Step::new("path")] }) }] },
        (true, false, false) => const { &[Plan { mode: Some("damage"), ..Plan::new("attack", CommandKind::Attack, const { &[Step::target("any", "targetId", false)] }) }, Plan { mode: Some("heal"), ..Plan::new("heal", CommandKind::Attack, const { &[Step::target("any", "targetId", true)] }) }] },
        (true, false, true) => const { &[Plan { mode: Some("damage"), ..Plan::new("attack", CommandKind::Attack, const { &[Step::target("any", "targetId", false)] }) }, Plan { mode: Some("heal"), ..Plan::new("heal", CommandKind::Attack, const { &[Step::target("any", "targetId", true)] }) }, Plan { mode: Some("damage"), aim: Aim::Path, ..Plan::new("attack-path", CommandKind::Attack, const { &[Step::new("path")] }) }] },
        (true, true, false) => const { &[Plan { mode: Some("damage"), ..Plan::new("attack", CommandKind::Attack, const { &[Step::target("any", "targetId", false)] }) }, Plan { mode: Some("heal"), ..Plan::new("heal", CommandKind::Attack, const { &[Step::target("any", "targetId", true)] }) }, Plan { mode: Some("heal"), aim: Aim::Source, ..Plan::new("self-heal", CommandKind::Attack, &[]) }] },
        (true, true, true) => const { &[Plan { mode: Some("damage"), ..Plan::new("attack", CommandKind::Attack, const { &[Step::target("any", "targetId", false)] }) }, Plan { mode: Some("heal"), ..Plan::new("heal", CommandKind::Attack, const { &[Step::target("any", "targetId", true)] }) }, Plan { mode: Some("heal"), aim: Aim::Source, ..Plan::new("self-heal", CommandKind::Attack, &[]) }, Plan { mode: Some("damage"), aim: Aim::Path, ..Plan::new("attack-path", CommandKind::Attack, const { &[Step::new("path")] }) }] },
    }
}
pub(super) fn abilities(kind: &str) -> &'static [Plan] {
    match kind {
        "4" => const { &[Plan { mode: Some("attack"), ..Plan::new("charge-attack", CommandKind::Charge, &[]) }] },
        "5" => const { &[Plan::new("stomp", CommandKind::Skill, &[])] },
        "6" => const { &[Plan::new("buff", CommandKind::Skill, &[])] },
        "7" => const { &[Plan::new("hook", CommandKind::Skill, const { &[Step::target("enemy", "targetId", true), Step::new("point")] })] },
        "14" => const { &[Plan { mode: Some("summon"), ..Plan::new("sacrifice-summon", CommandKind::Skill, const { &[Step::target("friend", "targetId", true)] }) }, Plan::new("sacrifice", CommandKind::Skill, const { &[Step::target("friend", "targetId", true), Step::new("column")] })] },
        "15" => const { &[Plan { mode: Some("attack"), ..Plan::new("charge-attack", CommandKind::Charge, &[]) }] },
        "19" => const { &[Plan::new("wall", CommandKind::Skill, const { &[Step::new("point")] })] },
        "21" => const { &[Plan { mode: Some("skill"), ..Plan::new("charge-skill", CommandKind::Charge, &[]) }, Plan::new("dash", CommandKind::Skill, const { &[Step::new("point"), Step::target("enemy", "targetId", false)] })] },
        "u2" => const { &[Plan { mode: Some("attack"), ..Plan::new("charge-attack", CommandKind::Charge, &[]) }] },
        "u6" => const { &[Plan { mode: Some("skill"), ..Plan::new("charge-skill", CommandKind::Charge, &[]) }, Plan::new("cross", CommandKind::Skill, const { &[Step::new("point")] })] },
        "u7" => const { &[Plan { free: true, ..Plan::new("giant", CommandKind::Skill, const { &[Step::target("any", "targetId", true), Step::new("point")] }) }] },
        "u14" => const { &[Plan::new("siphon", CommandKind::Skill, const { &[Step::target("any", "targetId", false), Step::target("any", "secondId", false)] })] },
        "u19" => const { &[Plan::new("revive", CommandKind::Skill, const { &[Step::new("death"), Step::new("point")] })] },
        "u21" => const { &[Plan::new("single-buff", CommandKind::Skill, const { &[Step::target("friend", "targetId", true)] })] },
        "u23" => const { &[Plan::new("superhook", CommandKind::Skill, const { &[Step::target("enemy", "targetId", true)] })] },
        "u24" => const { &[Plan::new("ice-mark", CommandKind::Skill, const { &[Step::new("point")] })] },
        _ => &[],
    }
}
pub(super) fn spells(kind: &str) -> &'static [Plan] {
    match kind {
        "8" => const { &[Plan::new("blast", CommandKind::Cast, const { &[Step::new("point")] })] },
        "25" => const { &[Plan { mode: Some("single"), ..Plan::new("reforge-one", CommandKind::Cast, &[]) }, Plan { mode: Some("double"), ..Plan::new("reforge-two", CommandKind::Cast, const { &[Step::target("friend", "sacrificeIds", true), Step::target("friend", "sacrificeIds", true)] }) }] },
        "u9" => const { &[Plan { mode: Some("row"), ..Plan::new("storm-row", CommandKind::Cast, const { &[Step::new("row")] }) }, Plan { mode: Some("column"), ..Plan::new("storm-col", CommandKind::Cast, const { &[Step::new("column")] }) }] },
        "u26" => const { &[Plan::new("cast", CommandKind::Cast, const { &[Step::target("any", "targetId", true)] })] },
        _ => CARD_ENCHANT,
    }
}
pub(super) fn reaction(kind: &str) -> Option<(Plan, Skip)> {
    match kind {
        "hit-pull" => Some((Plan { mode: Some("pull"), ..Plan::new("hit-pull", CommandKind::React, &[]) }, Skip::Optional)),
        "bounce" => Some((Plan::new("bounce", CommandKind::React, const { &[Step::new("point")] }), Skip::Never)),
        "hut-spawn" => Some((Plan::new("hut-spawn", CommandKind::React, const { &[Step::new("point")] }), Skip::UnlessForcedSpawn)),
        "death-shot" => Some((Plan::new("death-shot", CommandKind::React, const { &[Step::target("any", "targetId", false)] }), Skip::Optional)),
        "reflect" => Some((Plan::new("reflect", CommandKind::React, const { &[Step::target("any", "targetId", false)] }), Skip::Optional)),
        _ => None,
    }
}
