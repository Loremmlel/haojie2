//! 运行命令种类是编号枚举；字符串仅保留在协议边界和未知命令的错误兼容入口。
use crate::model::{Catalog, Command, Failure, State};
use crate::resolution::{Resolution, normalize_guards, terminal};
use crate::{combat, movement, preparation, runtime};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::ops::Deref;

macro_rules! command_kinds {
    ($($variant:ident => $wire:literal),+ $(,)?) => {
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum CommandKind { $($variant,)+ Unknown }
        pub const COMMANDS: &[&str] = &[$($wire,)+];
        impl CommandKind {
            pub fn as_str(&self) -> &str {
                match self { $(Self::$variant => $wire,)+ Self::Unknown => "" }
            }
        }
        impl From<&str> for CommandKind {
            fn from(value: &str) -> Self {
                match value { $($wire => Self::$variant,)+ _ => Self::Unknown }
            }
        }
    };
}
include!("../../data/command-timing.rs");

/// 命令时序由裁判和预检共用。两端只提取本地局面事实，限制顺序和例外由规则包决定。
pub(crate) fn stage(s: &State, c: &Command, catalog: &Catalog) -> Result<(), Failure> {
    stage_with_transit(s, c, || movement::transit(s, catalog))
}

pub(crate) fn stage_with_transit<'a>(
    s: &State,
    c: &Command,
    transit: impl Fn() -> Option<&'a str>,
) -> Result<(), Failure> {
    use crate::model::{Phase, Winner, ensure};
    if c.kind == CommandKind::Unknown {
        return Err(Failure::Unsupported("command-kind"));
    }
    ensure(
        s.version == 2,
        "此命令只接受浩劫2.0局面；旧版对局不会被静默迁移。",
    )?;
    ensure(
        !s.winner.is_some_and(Winner::terminal),
        "对局已经结束，可悔棋或开新局。",
    )?;
    let giant = c.kind == CommandKind::Skill
        && c.ability
            .as_ref()
            .or_else(|| s.unit(c.unit_id.as_deref().unwrap_or("")).map(|u| &u.kind))
            .is_some_and(|k| k.is("u7"));
    check_timing(c.kind, |condition| match condition {
        Condition::Pending => !s.pending.is_empty(),
        Condition::Closing => s.summon_slots == -1.0,
        Condition::Transit => transit()
            .is_some_and(|id| c.kind != CommandKind::Move || c.unit_id.as_deref() != Some(id)),
        Condition::Draft => s.phase == Phase::Draft,
        Condition::Setup => s.phase == Phase::Setup,
        Condition::Offer => s.summon_offer.is_some(),
        Condition::Synthesis => s.phase == Phase::Synthesis && !giant,
        Condition::BeforePlay => !matches!(s.phase, Phase::Play | Phase::Setup) && !giant,
    })
}

impl Default for CommandKind {
    fn default() -> Self {
        Self::Unknown
    }
}
impl Deref for CommandKind {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl PartialEq<&str> for CommandKind {
    fn eq(&self, rhs: &&str) -> bool {
        self.as_str() == *rhs
    }
}
impl Serialize for CommandKind {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}
impl<'de> Deserialize<'de> for CommandKind {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let value = String::deserialize(d)?;
        Ok(Self::from(value.as_str()))
    }
}

/// 一条命令独占一份工作局面。处理器只能借用它，失败时连同随机消耗和事件一起丢弃。
pub(crate) struct Draft(State);
impl Draft {
    fn new(root: &State) -> Self {
        Self(root.fork_command())
    }

    fn resolve(
        self,
        c: &Command,
        catalog: &Catalog,
        preview: bool,
        attack: Option<combat::Prepared>,
    ) -> Result<State, Failure> {
        let Self(mut s) = self;
        let mut ctx = Resolution {
            preview,
            ..Default::default()
        };
        match c.kind {
            CommandKind::Move | CommandKind::FinishMode => {
                movement::apply(&mut s, c, catalog, &mut ctx)?;
            }
            CommandKind::Attack | CommandKind::React => {
                normalize_guards(&mut s);
                combat::apply(&mut s, c, catalog, &mut ctx, attack)?;
            }
            CommandKind::Unknown => return Err(Failure::Unsupported("command-kind")),
            _ => {
                normalize_guards(&mut s);
                preparation::apply(&mut s, c, catalog, &mut ctx)?;
            }
        }
        if !preview {
            movement::sync(&mut s, catalog);
            terminal(&mut s, &mut ctx);
        }
        movement::refresh_transit(&mut s, c, catalog);
        Ok(s)
    }
}

/// 调用方已通过同一局面的阶段预检。保留已准备的攻击路径，不在预检中消费随机值。
pub(crate) fn preview(
    root: &State,
    c: &Command,
    catalog: &Catalog,
    attack: Option<combat::Prepared>,
) -> Result<State, Failure> {
    Draft::new(root).resolve(c, catalog, true, attack)
}

/// 正式结算沿用根的随机流。手工 AI 的概率带由 random_with 优先消费。
pub fn apply_runtime(s: &State, c: &Command, catalog: &Catalog) -> Result<State, Failure> {
    stage(s, c, catalog)?;
    Draft::new(s).resolve(c, catalog, false, None)
}

/// 策略只从公开根派生一次性模拟。模拟随机流在交还结果前移除。
impl Draft {
    pub(crate) fn simulation(view: &runtime::PublicPosition, seed: u32) -> Self {
        let mut draft = Draft::new(view.position());
        draft.0.rng = Some(seed).into();
        draft
    }

    pub(crate) fn apply_simulation(self, c: &Command, catalog: &Catalog) -> Result<State, Failure> {
        if self.0.mode.is_some() {
            return Err(Failure::Unsupported("classic-simulation-only"));
        }
        stage(&self.0, c, catalog)?;
        let mut next = self.resolve(c, catalog, false, None)?;
        next.rng = Default::default();
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Kind, Reaction, Winner, count_forks};
    use serde_json::json;

    #[test]
    fn draws_use_the_requested_source_and_discard_failed_payment() {
        let catalog = crate::catalog::embedded().unwrap();
        let mut s = runtime::create(19, false, &catalog).unwrap();
        s.heads[1] = 2.;
        s.events = vec![json!({"id":"old"})];
        let before = json!(s);
        let draw = Command::new("summon");
        let (result, drew) = crate::chance::track_draws(|| preview(&s, &draw, &catalog, None));
        assert!(matches!(result, Err(Failure::Uncertain)) && !drew);
        let (taped, cuts) =
            crate::chance::using(&[0.], None, || apply_runtime(&s, &draw, &catalog));
        let taped = taped.unwrap();
        assert!(cuts.is_none());
        assert_eq!(taped.rng, s.rng);
        assert_eq!(taped.hands[1][0].kind, catalog.pools["normal"][0]);
        assert_eq!(taped.events.len(), 1);
        assert_eq!(taped.events[0]["type"], "summon");

        let mut choose = draw.clone();
        choose.ultimate = Some(true);
        choose.chosen_kind = Some(Kind::Text("u12".into()));
        assert!(apply_runtime(&s, &choose, &catalog).is_err());
        assert_eq!(json!(s), before);
        s.auras_mut(1)
            .push(serde_json::from_value(json!({"kind":"laoqian"})).unwrap());
        let (chosen, drew) = crate::chance::track_draws(|| apply_runtime(&s, &choose, &catalog));
        let chosen = chosen.unwrap();
        assert!(!drew);
        assert!(chosen.hands[1][0].kind.is("u12"));
        assert_eq!(chosen.rng, s.rng);
        assert_eq!(chosen.heads[1], 0.);
        assert_eq!(s.heads[1], 2.);
    }

    #[test]
    fn one_reaction_draft_rejects_other_commands_and_ends_before_switch() {
        let (catalog, mut s) = runtime::play_state(19);
        let from = runtime::place_unit(&mut s, "2", 1, 5., 12., "source", &catalog).clone();
        s.units.clear();
        s.pending.push(Reaction::new("death-shot", &from, 20.));
        s.summon_slots = -1.;
        s.bases[2] = 5.;
        let before = json!(s);
        let (invalid, forks) = count_forks(|| apply_runtime(&s, &Command::new("move"), &catalog));
        assert!(matches!(
            invalid,
            Err(Failure::Invalid("请先处理当前待结算效果。"))
        ));
        assert_eq!(forks, [0, 0]);
        let mut shot = Command::new("react");
        shot.target_id = Some("base-2".into());
        let (next, forks) = count_forks(|| apply_runtime(&s, &shot, &catalog).unwrap());
        assert_eq!(forks, [0, 1]);
        assert_eq!(next.winner, Some(Winner::Side(1)));
        assert_eq!(next.ply, s.ply);
        assert!(next.pending.is_empty());
        assert_eq!(next.events.last().unwrap()["text"], "对局结束");
        assert_eq!(json!(s), before);
    }
}
