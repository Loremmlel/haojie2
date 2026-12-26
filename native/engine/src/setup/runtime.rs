//! 原生开局与公开观察边界。随机状态只留在权威局面，策略接口采用明确白名单。
use crate::model::{Catalog, State};
use crate::resolution::Resolution;
use serde_json::{Value, json};
mod projection;

/// 独立的只读公开根；共享实体与冷字段，不包含权威 RNG、日志或完整状态的反向引用。
pub struct PublicPosition {
    position: State,
    pub viewer: usize,
}
impl PublicPosition {
    pub fn position(&self) -> &State {
        &self.position
    }
    pub(crate) fn into_position(self) -> State {
        self.position
    }
    pub(crate) fn observation(&self) -> Value {
        observation(&self.position)
    }

    /// 只允许从已经投影的普通局派生。模拟种子只在本次命令的临时裁判内有效。
    pub(crate) fn simulation(&self, seed: u32) -> Simulation {
        let mut state = self.position.fork();
        state.seed = Some(seed).into();
        state.rng = Some(seed).into();
        Simulation(state)
    }
}

pub(crate) struct Simulation(State);
impl Simulation {
    pub(crate) fn apply(
        self,
        command: &crate::model::Command,
        catalog: &Catalog,
    ) -> Result<PublicPosition, crate::model::Failure> {
        if self.0.mode.is_some() {
            return Err(crate::model::Failure::Unsupported(
                "classic-simulation-only",
            ));
        }
        let mut next = crate::command::apply_runtime(&self.0, command, catalog)?;
        next.seed = Default::default();
        next.rng = Default::default();
        next.events.clear();
        next.log = Default::default();
        next.deploy_rows = Default::default();
        let viewer = viewer(&next);
        if let Some(draft) = next.shrine_draft.as_ref() {
            let visible = draft
                .visible(viewer)
                .ok_or(crate::model::Failure::Invalid("神龛揭示状态无效。"))?;
            next.shrine_draft = Some(visible.into()).into();
        }
        Ok(PublicPosition {
            position: next,
            viewer,
        })
    }
}

pub fn public_view(s: &State, viewer: usize) -> Result<PublicPosition, String> {
    if ![1, 2].contains(&viewer) {
        return Err("viewer must be 1 or 2".into());
    }
    let mut position = State {
        version: s.version,
        serial: s.serial,
        ply: s.ply,
        active: s.active,
        phase: s.phase,
        summon_slots: s.summon_slots,
        turns: s.turns.clone(),
        bases: s.bases.clone(),
        heads: s.heads.clone(),
        bonus: s.bonus.clone(),
        rng: Default::default(),
        seed: Default::default(),
        winner: s.winner,
        transit_unit_id: s.transit_unit_id.clone(),
        units: s.units.clone(),
        landmarks: s
            .landmarks
            .as_ref()
            .map(|a| a.iter().map(crate::model::Unit::fork).collect()),
        pending: s.pending.iter().map(crate::model::Reaction::fork).collect(),
        deaths: std::rc::Rc::clone(&s.deaths),
        clock_frames: s.clock_frames.clone(),
        entities: s.entities.clone(),
        hands: s.hands.clone(),
        auras: s.auras.clone(),
        hazards: s.hazards.clone(),
        ice_marks: s.ice_marks.clone(),
        siphons: s.siphons.clone(),
        events: vec![],
        base_effects: s.base_effects.clone(),
        deploy_rows: Default::default(),
        log: Default::default(),
        mode: s.mode.clone(),
        shrine_draft: s
            .shrine_draft
            .as_ref()
            .map(|d| {
                d.visible(viewer)
                    .map(std::rc::Rc::new)
                    .ok_or("神龛揭示状态无效。")
            })
            .transpose()?
            .into(),
        summon_offer: s.summon_offer.clone(),
        shrine_setup_done: s.shrine_setup_done.clone(),
        regular_summons: s.regular_summons,
        extra: Default::default(),
    };
    projection::restrict(&mut position)?;
    Ok(PublicPosition { position, viewer })
}

pub fn create(seed: u32, shrine: bool, catalog: &Catalog) -> Result<State, String> {
    let seed = if seed == 0 { 2654435769 } else { seed };
    let mut s = State {
        entities: Default::default(),
        version: 2,
        serial: 1,
        seed: Some(seed).into(),
        rng: Some(seed).into(),
        ply: 1.,
        active: 1,
        phase: crate::model::Phase::Summon,
        summon_slots: 2.,
        bases: crate::model::Sides {
            one: 300.,
            two: 300.,
            extra: Default::default(),
        },
        turns: Default::default(),
        heads: Default::default(),
        bonus: Default::default(),
        base_effects: Default::default(),
        units: Default::default(),
        landmarks: None,
        clock_frames: None,
        hands: Default::default(),
        auras: Default::default(),
        pending: vec![],
        deaths: Default::default(),
        hazards: Default::default(),
        ice_marks: Default::default(),
        siphons: Default::default(),
        transit_unit_id: Default::default(),
        deploy_rows: Default::default(),
        winner: None,
        mode: Default::default(),
        regular_summons: Default::default(),
        shrine_draft: Default::default(),
        summon_offer: Default::default(),
        shrine_setup_done: Default::default(),
        log: Default::default(),
        events: vec![],
        extra: Default::default(),
    };
    let mut ctx = Resolution::default();
    if shrine {
        s.mode = Some("shrine".into()).into();
        s.phase = "shrine-draft".into();
        s.ply = 0.0;
        s.summon_slots = 0.0;
        s.auras = Some(Default::default()).into();
        s.landmarks = Some(vec![]);
        s.shrine_setup_done = Some(vec![]).into();
        let mut offers = crate::model::Sides::default();
        for p in 1..=2 {
            let mut pool = catalog.pools["shrine"].clone();
            let mut choices = vec![];
            for _ in 0..3 {
                let index = (s.random(false).map_err(|e| format!("{e:?}"))? * pool.len() as f64)
                    .floor() as usize;
                choices.push(pool.remove(index));
            }
            offers[p] = choices;
        }
        s.shrine_draft = Some(
            crate::model::ShrineDraft {
                offers,
                committed: Default::default(),
                choices: Default::default(),
                revealed: false,
                extra: Default::default(),
            }
            .into(),
        )
        .into();
        ctx.emit(
            &mut s,
            json!({"type":"turn","text":"第0回合 · 秘密选择神龛"}),
            Some("双方各抽3个神龛；双方锁定后同时公布选择".into()),
        );
    } else {
        crate::lifecycle::begin(&mut s, catalog, &mut ctx).map_err(|e| format!("{e:?}"))?;
    }
    Ok(s)
}
pub fn viewer(s: &State) -> usize {
    s.pending.first().map(|r| r.owner).unwrap_or(s.active)
}
pub fn observe(s: &State, viewer: usize) -> Result<Value, String> {
    Ok(public_view(s, viewer)?.observation())
}

fn observation(s: &State) -> Value {
    let mut output = json!({
        "version": s.version, "serial": s.serial, "ply": s.ply, "active": s.active,
        "phase": s.phase, "summonSlots": s.summon_slots, "turns": s.turns,
        "bases": s.bases, "baseEffects": s.base_effects, "heads": s.heads,
        "hands": s.hands, "bonus": s.bonus, "units": s.units, "pending": s.pending,
        "deaths": s.deaths, "hazards": s.hazards, "siphons": s.siphons, "iceMarks": s.ice_marks,
        "deployRows": s.live_rows(),
    });
    macro_rules! optional {
        ($key:literal,$field:ident) => {
            if let Some(v) = s.$field.as_ref() {
                output[$key] = json!(v);
            }
        };
    }
    optional!("mode", mode);
    optional!("landmarks", landmarks);
    optional!("auras", auras);
    if !s.regular_summons.missing() {
        output["regularSummons"] = json!(s.regular_summons);
    }
    optional!("summonOffer", summon_offer);
    optional!("shrineSetupDone", shrine_setup_done);
    optional!("clockFrames", clock_frames);
    if let Some(w) = s.winner.filter(|v| v.terminal()) {
        output["winner"] = json!(w);
    }
    optional!("transitUnitId", transit_unit_id);
    optional!("shrineDraft", shrine_draft);
    output
}

#[cfg(test)]
pub(crate) fn play_state(seed: u32) -> (Catalog, State) {
    let catalog = crate::catalog::embedded().unwrap();
    let mut s = create(seed, false, &catalog).unwrap();
    s.phase = "play".into();
    s.summon_slots = 0.0;
    s.ply = 5.0;
    s.turns[1] = 3.0;
    s.turns[2] = 2.0;
    (catalog, s)
}

#[cfg(test)]
pub(crate) fn place_unit<'a>(
    s: &'a mut State,
    kind: &str,
    owner: usize,
    x: f64,
    y: f64,
    id: &str,
    catalog: &Catalog,
) -> &'a mut crate::model::Unit {
    let mut u =
        crate::resolution::template(s, kind, owner, crate::model::Point { x, y }, id, catalog);
    u.born = 0.0;
    s.units.push(u);
    s.units.last_mut().unwrap()
}
