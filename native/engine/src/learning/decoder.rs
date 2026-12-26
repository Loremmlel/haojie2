//! 来源、动作、参数的惰性合法解码树；参数前缀不是游戏状态或搜索深度。
use crate::{
    inspection::Queries,
    learning::timing::{self, Phase},
    model::{Catalog, Command, State},
    options::{self, Action},
};
use rustc_hash::FxHashMap;
use serde_json::{Value, json};
use std::rc::Rc;
mod blocking;
mod path;
mod tactics;
pub(super) use tactics::{Tactics, immediate_win};

#[derive(Clone, Copy)]
struct Parameter {
    action: usize,
    offset: usize,
    depth: usize,
    memo: usize,
}
impl Parameter {
    fn root(action: usize) -> Self {
        Self {
            action,
            offset: 0,
            depth: 0,
            memo: action,
        }
    }
    fn child(self, memo: usize, repeat: bool) -> Self {
        Self {
            offset: self.offset + usize::from(!repeat),
            depth: self.depth + 1,
            memo,
            ..self
        }
    }
}
type Branches = (usize, Rc<[(Command, bool)]>);
#[derive(Default)]
struct Completion {
    legal: Option<bool>,
    branches: Option<Branches>,
}

#[derive(Clone)]
enum Stage {
    Root,
    Source(Rc<[usize]>),
    Parameters(Parameter),
    Leaf,
}

#[derive(Clone)]
struct Node {
    command: Command,
    stage: Stage,
    children: Option<Vec<usize>>,
}
pub(super) struct Expanded<'a> {
    pub(super) command: Option<&'a Command>,
    pub(super) children: &'a [usize],
    nodes: &'a [Node],
    pub(super) stage: usize,
    pub(super) focus: &'static str,
}
impl Expanded<'_> {
    pub(super) fn options(&self) -> impl Iterator<Item = (&Command, bool)> {
        self.children.iter().map(|&id| {
            let node = &self.nodes[id];
            (&node.command, matches!(node.stage, Stage::Leaf))
        })
    }
}
pub struct Choices {
    pub command: Option<Command>,
    pub children: Vec<usize>,
    pub commands: Vec<Command>,
    pub leaves: Vec<bool>,
    pub stage: usize,
    pub focus: &'static str,
}

#[derive(Default)]
pub struct Decoder {
    actions: Vec<Action>,
    nodes: Vec<Node>,
    pub(super) queries: Queries,
    completions: Vec<Completion>,
    revival_points: FxHashMap<(usize, String), Vec<crate::model::Point>>,
}

impl Decoder {
    pub fn new(s: &State, catalog: &Catalog) -> Result<Self, String> {
        let mut decoder = Self::default();
        decoder.prepare(s, catalog)?;
        Ok(decoder)
    }
    fn prepare(&mut self, s: &State, catalog: &Catalog) -> Result<(), String> {
        if s.mode.is_some() {
            return Err("decoder supports classic only".into());
        }
        let mut actions = timing::measure(Phase::Actions, || {
            options::actions(s, crate::runtime::viewer(s), catalog, &mut self.queries)
        })?;
        for a in &mut actions {
            super::parameters::bind_steps(s, a);
        }
        self.completions = (0..actions.len()).map(|_| Completion::default()).collect();
        self.actions = actions;
        self.nodes.push(Node {
            command: Command::new(""),
            stage: Stage::Root,
            children: None,
        });
        Ok(())
    }
    // 边界只需证明至少有两个合法完整命令。未取得见证仍回到惰性解码，不据此判为强制步。
    pub(super) fn known_choice(&mut self, s: &State, catalog: &Catalog) -> Result<bool, String> {
        let actor = s.active;
        if !s.pending.is_empty() || crate::runtime::viewer(s) != actor {
            return Ok(false);
        }
        let q = &mut self.queries;
        if s.phase == "summon" {
            let mut c = Command::new("summon");
            for ultimate in [false, true] {
                c.ultimate = Some(ultimate);
                if options::inspect(s, actor, &c, catalog, q)? == "invalid" {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        if s.phase != "play" || s.summon_slots == -1. {
            return Ok(false);
        }
        for card in s.hands[actor].iter() {
            let d = catalog.by_kind(&card.kind);
            if d.spell.is_some() || d.weapon.is_some() || d.aura {
                continue;
            }
            let mut c = Command::new("deploy");
            c.card_id = Some(card.id.as_str().into());
            c.charge = Some(false);
            if options::permitted_command(s, actor, &c) {
                use crate::model::Failure;
                match q.deployment_cells(s, &c, catalog) {
                    Ok(mut cells) => {
                        if cells.nth(1).is_some() {
                            return Ok(true);
                        }
                    }
                    Err(Failure::Invalid(_) | Failure::InvalidOwned(_)) => {}
                    Err(error) => return Err(format!("point preparation failed: {error:?}")),
                }
            }
        }
        for u in s.pieces().filter(|u| u.owner == actor && !u.runner()) {
            let stats = q.attributes(s, u, catalog);
            if stats.movement <= 0. || (u.mode == "none" && stats.operations_left <= 0.) {
                continue;
            }
            let Some(mut action) = options::unit_actions(s, u, catalog, &stats)
                .into_iter()
                .find(|a| a.command.kind == "move")
            else {
                continue;
            };
            if !options::allowed(s, actor, &mut action, catalog, q)? {
                continue;
            }
            let mut c = action.command;
            let mut found = false;
            for p in crate::geometry::neighbors(u.at()) {
                c.x = Some(p.x);
                c.y = Some(p.y);
                if options::inspect(s, actor, &c, catalog, q)? == "available" {
                    if found {
                        return Ok(true);
                    }
                    found = true;
                }
            }
        }
        Ok(false)
    }
    fn child_parameter(
        &self,
        s: &State,
        p: Parameter,
        memo: usize,
        repeat: bool,
        c: &Command,
    ) -> Parameter {
        let mut child = p.child(memo, repeat);
        if self.actions[p.action]
            .steps
            .get(child.offset)
            .is_some_and(|step| step.kind == "direction")
            && !super::parameters::needs_direction(s, c)
        {
            child.offset += 1;
        }
        child
    }
    fn branches(
        &mut self,
        s: &State,
        catalog: &Catalog,
        p: Parameter,
        c: &Command,
    ) -> Result<Branches, String> {
        if let Some(branches) = &self.completions[p.memo].branches {
            return Ok(branches.clone());
        }
        let _scope = timing::scope(Phase::Parameters);
        let last = p.offset + 1 == self.actions[p.action].steps.len();
        // 只有规则预检能完整判定时才跨同模板亡者共享落点，濒死施法仍逐条裁决。
        let revival = (last && self.actions[p.action].id == "revive")
            .then(|| {
                s.deaths
                    .iter()
                    .find(|r| r["id"].as_str() == c.death_id.as_deref())
            })
            .flatten()
            .map(|r| (p.action, crate::preparation::kind(&r["kind"]).key()));
        if let Some(key) = &revival
            && !self.revival_points.contains_key(key)
            && let Some(points) =
                options::points(s, crate::runtime::viewer(s), c, catalog, &mut self.queries)?
            && points.iter().all(|(_, status)| *status == "available")
        {
            self.revival_points
                .insert(key.clone(), points.into_iter().map(|(at, _)| at).collect());
        }
        let choices = if let Some(points) = revival.and_then(|k| self.revival_points.get(&k)) {
            points
                .iter()
                .map(|at| {
                    (
                        Command {
                            x: Some(at.x),
                            y: Some(at.y),
                            ..c.clone()
                        },
                        false,
                    )
                })
                .collect()
        } else {
            super::parameters::expand(
                s,
                c,
                &self.actions[p.action],
                self.actions[p.action].steps[p.offset],
                last,
                catalog,
                &mut self.queries,
            )?
        };
        let first = self.completions.len();
        self.completions
            .resize_with(first + choices.len(), Completion::default);
        // 目标、方向等到实际探测时再逐个预检。来源只需一条见证，选中后仍按原顺序验完。
        if last
            && !super::parameters::deferred(self.actions[p.action].steps[p.offset])
            && c.kind != "move"
            && p.depth < 256
        {
            for memo in &mut self.completions[first..] {
                memo.legal = Some(true);
            }
        }
        let branches: Branches = (first, choices.into());
        self.completions[p.memo].branches = Some(branches.clone());
        Ok(branches)
    }
    fn completable(
        &mut self,
        s: &State,
        catalog: &Catalog,
        p: Parameter,
        c: &Command,
    ) -> Result<bool, String> {
        super::interrupt::check()?;
        if let Some(legal) = self.completions[p.memo].legal {
            return Ok(legal);
        }
        if p.depth > 256 {
            return Err("command parameter depth exceeds rule representation".into());
        }
        // 只需存在性时先找便宜的合法见证。冲撞的随机落脚、直行和多参数仍走完整枚举。
        if p.depth == 0
            && self.actions[p.action].steps.len() == 1
            && self.actions[p.action].steps[0].kind == "point"
        {
            let actor = crate::runtime::viewer(s);
            if c.kind == "deploy" {
                let legal = options::permitted_command(s, actor, c)
                    && match self.queries.has_deployment_cell(s, c, catalog) {
                        Ok(found) => found,
                        Err(
                            crate::model::Failure::Invalid(_)
                            | crate::model::Failure::InvalidOwned(_),
                        ) => false,
                        Err(error) => return Err(format!("point preparation failed: {error:?}")),
                    };
                self.completions[p.memo].legal = Some(legal);
                return Ok(legal);
            } else if self.actions[p.action].id == "blast" {
                // 只证明手牌可选。未找到见证时仍枚举整个点域，选中手牌后也照常逐点裁决。
                let probe = Command {
                    x: Some(1.),
                    y: Some(1.),
                    ..c.clone()
                };
                if super::parameters::legal(s, &probe, catalog, &mut self.queries)? {
                    self.completions[p.memo].legal = Some(true);
                    return Ok(true);
                }
            } else if c.kind == "move"
                && let Some(u) = c.unit_id.as_deref().and_then(|id| s.unit(id))
                && !u.runner()
            {
                let mut probe = c.clone();
                for at in crate::geometry::neighbors(u.at()) {
                    probe.x = Some(at.x);
                    probe.y = Some(at.y);
                    if options::inspect(s, actor, &probe, catalog, &mut self.queries)?
                        == "available"
                    {
                        self.completions[p.memo].legal = Some(true);
                        return Ok(true);
                    }
                }
            }
        }
        let legal = if self.actions[p.action]
            .steps
            .get(p.offset)
            .is_some_and(|step| step.kind == "path")
        {
            // 炎魔之心的存在性探测不把试走的整棵路径树存入 completions。
            path::completable(s, c, catalog, &mut self.queries)?
        } else if p.offset == self.actions[p.action].steps.len() {
            super::parameters::legal(s, c, catalog, &mut self.queries)?
        } else {
            let (first, choices) = self.branches(s, catalog, p, c)?;
            let mut found = false;
            for (i, (next, repeat)) in choices.iter().enumerate() {
                if self.completable(
                    s,
                    catalog,
                    self.child_parameter(s, p, first + i, *repeat, next),
                    next,
                )? {
                    found = true;
                    break;
                }
            }
            found
        };
        self.completions[p.memo].legal = Some(legal);
        Ok(legal)
    }
    fn push(&mut self, command: Command, stage: Stage) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            command,
            stage,
            children: None,
        });
        id
    }
    /// 零克隆借用展开：供搜索解码与选项编码直接读取子节点命令，避免整组 Vec<Command> 拷贝。
    pub(super) fn expand(
        &mut self,
        s: &State,
        catalog: &Catalog,
        prefix: usize,
    ) -> Result<Expanded<'_>, String> {
        super::interrupt::check()?;
        if self.nodes.is_empty() {
            self.prepare(s, catalog)?;
        }
        let node = self.nodes.get(prefix).ok_or("unknown decoder prefix")?;
        let stage = match &node.stage {
            Stage::Root => 0,
            Stage::Source(_) => 1,
            _ => 2,
        };
        let focus = match &node.stage {
            Stage::Root => "source",
            Stage::Parameters(p) => {
                let step = self.actions[p.action].steps[p.offset];
                if step.kind == "target" {
                    step.field
                } else {
                    step.kind
                }
            }
            _ => "action",
        };
        if matches!(node.stage, Stage::Leaf) {
            return Ok(Expanded {
                command: Some(&self.nodes[prefix].command),
                children: &[],
                nodes: &self.nodes,
                stage,
                focus,
            });
        }
        if node.children.is_none() {
            let mut children = vec![];
            match node.stage.clone() {
                Stage::Root => {
                    let mut groups: Vec<(Command, Vec<usize>)> = vec![];
                    for a in 0..self.actions.len() {
                        let c = &self.actions[a].command;
                        if let Some((_, indices)) = groups.iter_mut().find(|(src, _)| {
                            src.unit_id == c.unit_id
                                && (c.unit_id.is_some() || src.card_id == c.card_id)
                        }) {
                            indices.push(a);
                            continue;
                        }
                        let c = c.clone();
                        if self.completable(s, catalog, Parameter::root(a), &c)? {
                            let mut source = Command::new("");
                            source.unit_id = c.unit_id.clone();
                            // 来源按单位归组时，不把某张手牌锁入整组的前缀。
                            if source.unit_id.is_none() {
                                source.card_id = c.card_id.clone();
                            }
                            groups.push((source, vec![a]));
                        }
                    }
                    for (c, group) in groups {
                        children.push(self.push(c, Stage::Source(group.into())));
                    }
                }
                Stage::Source(group) => {
                    for &a in group.iter() {
                        // 根上找到第一条合法动作就能确认来源，其他动作延迟到选择该来源时再验。
                        let command = self.actions[a].command.clone();
                        if !self.completable(s, catalog, Parameter::root(a), &command)? {
                            continue;
                        }
                        let stage = if self.actions[a].steps.is_empty() {
                            Stage::Leaf
                        } else {
                            Stage::Parameters(Parameter::root(a))
                        };
                        children.push(self.push(command, stage));
                    }
                }
                Stage::Parameters(p) => {
                    let command = node.command.clone();
                    let (first, choices) = self.branches(s, catalog, p, &command)?;
                    for (i, (next, repeat)) in choices.iter().enumerate() {
                        let child = self.child_parameter(s, p, first + i, *repeat, next);
                        if self.completable(s, catalog, child, next)? {
                            let stage = if child.offset == self.actions[p.action].steps.len() {
                                Stage::Leaf
                            } else {
                                Stage::Parameters(child)
                            };
                            children.push(self.push(next.clone(), stage));
                        }
                    }
                    // 子节点已持有命令及后继索引，不再重复持有整组候选命令。
                    self.completions[p.memo].branches = None;
                }
                Stage::Leaf => unreachable!(),
            }
            self.nodes[prefix].children = Some(children);
        }
        let children = self.nodes[prefix].children.as_deref().unwrap();
        Ok(Expanded {
            command: None,
            children,
            nodes: &self.nodes,
            stage,
            focus,
        })
    }
    pub fn front(
        &mut self,
        s: &State,
        catalog: &Catalog,
        prefix: usize,
    ) -> Result<Choices, String> {
        let expanded = self.expand(s, catalog, prefix)?;
        let (commands, leaves) = expanded
            .options()
            .map(|(c, leaf)| (c.clone(), leaf))
            .unzip();
        Ok(Choices {
            command: expanded.command.cloned(),
            children: expanded.children.to_vec(),
            leaves,
            commands,
            stage: expanded.stage,
            focus: expanded.focus,
        })
    }
    pub fn choices(
        &mut self,
        s: &State,
        catalog: &Catalog,
        prefix: usize,
    ) -> Result<Value, String> {
        let front = self.front(s, catalog, prefix)?;
        Ok(if let Some(command) = front.command {
            json!({"leaf":true, "command":command})
        } else {
            json!({"leaf":false, "next":front.children, "stage":front.stage,
                   "focus":front.focus, "choices":front.commands})
        })
    }
    pub(super) fn release_queries(&mut self) {
        self.queries = Queries::default();
    }
    pub fn trace(
        &mut self,
        s: &State,
        catalog: &Catalog,
        command: &Command,
    ) -> Result<Vec<(usize, usize)>, String> {
        // 合成材料是集合；逐前缀匹配集合成员，其他数组保留顺序。
        fn agrees(part: &Value, full: &Value) -> bool {
            part.as_object().is_some_and(|p| {
                p.iter().all(|(k, v)| {
                    if k == "type" && v == "" {
                        return true;
                    }
                    if k == "materialIds" {
                        return v.as_array().is_some_and(|a| {
                            a.iter()
                                .all(|v| full[k].as_array().is_some_and(|f| f.contains(v)))
                        });
                    }
                    if k == "path" || k == "sacrificeIds" {
                        return v
                            .as_array()
                            .is_some_and(|a| full[k].as_array().is_some_and(|f| f.starts_with(a)));
                    }
                    full.get(k) == Some(v)
                })
            })
        }
        fn visit(
            d: &mut Decoder,
            s: &State,
            catalog: &Catalog,
            id: usize,
            target: &Value,
            path: &mut Vec<(usize, usize)>,
        ) -> Result<bool, String> {
            let front = d.choices(s, catalog, id)?;
            if front["leaf"] == true {
                return Ok(agrees(&front["command"], target) && agrees(target, &front["command"]));
            }
            for (i, c) in front["choices"].as_array().unwrap().iter().enumerate() {
                if agrees(c, target) {
                    path.push((id, i));
                    if visit(
                        d,
                        s,
                        catalog,
                        front["next"][i].as_u64().unwrap() as usize,
                        target,
                        path,
                    )? {
                        return Ok(true);
                    }
                    path.pop();
                }
            }
            Ok(false)
        }
        // 历史诊断按已执行命令回查前缀，也接受早期记录里的等价来向。
        let mut canonical = command.clone();
        if command.kind == "attack" && command.path.is_none() {
            if super::parameters::needs_direction(s, command) {
                if command.direction.is_none() {
                    canonical.direction = super::parameters::attack_directions(
                        s,
                        command,
                        catalog,
                        &mut self.queries,
                    )
                    .1
                    .map(std::borrow::Cow::Borrowed);
                }
            } else if command.direction.is_some()
                && options::inspect(
                    s,
                    crate::runtime::viewer(s),
                    command,
                    catalog,
                    &mut self.queries,
                )? != "invalid"
            {
                canonical.direction = None;
            }
        }
        // 旧解码器为失效的小屋反应保留了所有棋盘格。仅回查已合法的等价坐标。
        if command.kind == "react"
            && crate::shrines::point(command).is_ok_and(crate::geometry::inside)
            && let Some(r) = s.pending.first()
            && r.kind == "hut-spawn"
            && crate::reactions::hut_points(s, r, catalog).is_empty()
            && options::inspect(
                s,
                crate::runtime::viewer(s),
                command,
                catalog,
                &mut self.queries,
            )? != "invalid"
        {
            canonical.x = None;
            canonical.y = None;
        }
        let mut path = vec![];
        if !visit(
            self,
            s,
            catalog,
            0,
            &serde_json::to_value(&canonical).map_err(|e| e.to_string())?,
            &mut path,
        )? {
            return Err("legal teacher command absent from decoder".into());
        }
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{place_unit, play_state};

    #[test]
    fn decoder_borrows_static_steps_and_binds_only_training_choices() {
        use std::borrow::Cow;
        let (catalog, mut s) = play_state(35);
        place_unit(&mut s, "1", 1, 4., 6., "source", &catalog);
        place_unit(&mut s, "1", 2, 4., 5., "target", &catalog);
        let view = crate::runtime::public_view(&s, 1).unwrap();
        let decoder = Decoder::new(view.position(), &catalog).unwrap();
        let find = |kind: &str| {
            decoder
                .actions
                .iter()
                .find(|a| a.command.unit_id.as_deref() == Some("source") && a.command.kind == kind)
                .unwrap()
        };
        let movement = find("move");
        assert!(matches!(movement.steps, Cow::Borrowed(_)));
        assert_eq!(movement.steps[0].kind, "point");
        let attack = find("attack");
        assert!(matches!(attack.steps, Cow::Owned(_)));
        assert_eq!(
            attack.steps.iter().map(|p| p.kind).collect::<Vec<_>>(),
            ["target", "direction"]
        );
    }

    #[test]
    fn blast_witness_defers_points_and_preserves_every_legal_leaf() {
        for enemy in [None, Some("1"), Some("u3")] {
            let (catalog, mut s) = play_state(35);
            s.hands[1].push(serde_json::from_value(json!({"id":"bomb","kind":8})).unwrap());
            if let Some(kind) = enemy {
                place_unit(&mut s, kind, 2, 2., 2., "target", &catalog);
            }
            let before = json!(s);
            let leaves = |witness: bool| {
                let mut d = Decoder::new(&s, &catalog).unwrap();
                let index = d.actions.iter().position(|a| a.id == "blast").unwrap();
                if !witness {
                    d.actions[index].id = "unpruned".into();
                }
                let root = d.front(&s, &catalog, 0).unwrap();
                let i = root
                    .commands
                    .iter()
                    .position(|c| c.card_id.as_deref() == Some("bomb"))
                    .unwrap();
                assert_eq!(d.completions[index].branches.is_none(), witness);
                let source = d.front(&s, &catalog, root.children[i]).unwrap();
                let points = d.front(&s, &catalog, source.children[0]).unwrap();
                assert_eq!(points.commands.len(), 96);
                assert!(points.leaves.iter().all(|&leaf| leaf));
                json!(points.commands)
            };
            assert_eq!(leaves(true), leaves(false));
            assert_eq!(json!(s), before);
        }
    }

    #[test]
    fn skill_pruning_preserves_ordered_legal_leaves() {
        for k in ["21", "7", "14", "u14", "u19"] {
            let (catalog, mut s) = play_state(35);
            let u = place_unit(&mut s, k, 1, 4., 6., "caster", &catalog);
            if k == "21" {
                u.reserve.charge = 2.;
                u.reserve.ready_charge = 2.;
                u.reserve.charge_type = crate::model::ChargeMode::parse("skill");
            }
            for (id, kind, p, x, y) in [
                ("cannon", "14", 1, 3., 6.),
                ("foe", "17p", 2, 4., 8.),
                ("friend", "2", 1, 5., 6.),
                ("block", "5", 2, 6., 7.),
                ("far", "1", 2, 8., 12.),
                ("neutral", "grave", 2, 4., 5.),
            ] {
                place_unit(&mut s, kind, p, x, y, id, &catalog);
            }
            for (id, kind) in [("d1", 1), ("d2", 1), ("d3", 5)] {
                Rc::make_mut(&mut s.deaths)
                    .push(Rc::new(json!({"id":id,"kind":kind,"owner":1,"ply":4})));
            }
            let view = crate::runtime::public_view(&s, 1).unwrap();
            let s = view.position();
            let leaves = |reference: bool| {
                let mut d = Decoder::new(s, &catalog).unwrap();
                if reference {
                    // 仅关闭训练端的组合域捷径，保留原始参数序和完整规则预检。
                    for a in &mut d.actions {
                        if a.command.unit_id.as_deref() == Some("caster")
                            && a.command.kind == "skill"
                        {
                            a.id = "unpruned".into();
                        }
                    }
                }
                let mut queue = vec![0];
                let mut leaves = vec![];
                while let Some(id) = queue.pop() {
                    let f = d.front(s, &catalog, id).unwrap();
                    for (next, c) in f.children.iter().zip(&f.commands).rev() {
                        if c.unit_id.as_deref() == Some("caster")
                            && (f.stage == 0 || c.kind == "skill")
                        {
                            queue.push(*next);
                        }
                    }
                    if let Some(c) = f.command {
                        leaves.push(serde_json::to_value(c).unwrap());
                    }
                }
                leaves
            };
            let expected = leaves(true);
            assert!(!expected.is_empty(), "{k}");
            assert_eq!(leaves(false), expected, "{k}");
        }
    }

    #[test]
    fn attack_targets_preserve_friendly_fire_healing_and_neutral_order() {
        for kind in ["9", "2", "sage", "s5"] {
            let (catalog, mut state) = play_state(73);
            place_unit(&mut state, kind, 1, 5., 6., "source", &catalog);
            for (id, target, x, y, owner) in [
                ("friend", "1", 4., 6., 1),
                ("friendly-fire", "16", 6., 6., 1),
                ("neutral", "grave", 5., 5., 1),
                ("enemy", "1", 5., 7., 2),
            ] {
                place_unit(&mut state, target, owner, x, y, id, &catalog);
            }
            let view = crate::runtime::public_view(&state, 1).unwrap();
            let s = view.position();
            let mut decoder = Decoder::new(s, &catalog).unwrap();
            let source = decoder
                .front(s, &catalog, 0)
                .unwrap()
                .children
                .into_iter()
                .find(|&i| decoder.nodes[i].command.unit_id.as_deref() == Some("source"))
                .unwrap();
            let actions = decoder.front(s, &catalog, source).unwrap();
            let mut checked = 0;
            for (id, c) in actions.children.into_iter().zip(actions.commands) {
                if c.kind != "attack" || c.target_id.is_some() {
                    continue;
                }
                let mut expected = Vec::new();
                for target in s.pieces() {
                    let mut probe = c.clone();
                    probe.target_id = Some(target.id.as_str().into());
                    if super::super::parameters::legal(s, &probe, &catalog, &mut Queries::default())
                        .unwrap()
                    {
                        expected.push(probe.target_id);
                    }
                }
                let targets = decoder.front(s, &catalog, id).unwrap();
                let actual: Vec<_> = targets
                    .commands
                    .into_iter()
                    .filter(|v| {
                        v.target_id
                            .as_deref()
                            .is_some_and(|id| s.unit(id).is_some())
                    })
                    .map(|v| v.target_id)
                    .collect();
                assert_eq!(actual, expected, "{kind}");
                checked += 1;
            }
            assert!(checked > 0, "{kind}");
        }
    }

    #[test]
    fn attacks_have_one_representation_per_selectable_direction() {
        for (kind, victim, silence, sensitive) in [
            ("9", "13", false, false),
            ("u20", "13", false, true),
            ("u20", "13", true, false),
            ("9", "24", false, true),
            ("9", "24", true, false),
        ] {
            let (catalog, mut s) = play_state(73);
            let u = place_unit(&mut s, kind, 1, 4., 6., "source", &catalog);
            if victim != "24" {
                u.silenced = silence;
            }
            let v = place_unit(&mut s, victim, 2, 5., 7., "victim", &catalog);
            if victim == "24" {
                v.silenced = silence;
            }
            let mut d = Decoder::new(&s, &catalog).unwrap();
            let mut queue = vec![0];
            let mut directions = vec![];
            while let Some(prefix) = queue.pop() {
                let front = d.front(&s, &catalog, prefix).unwrap();
                queue.extend(front.children.into_iter().rev());
                if let Some(c) = front.command
                    && c.kind == "attack"
                    && c.target_id.as_deref() == Some("victim")
                {
                    directions.push(c.direction);
                }
            }
            let mut historical = Command::new("attack");
            historical.unit_id = Some(Rc::from("source"));
            historical.target_id = Some(Rc::from("victim"));
            if !sensitive {
                historical.direction = Some("down".into());
            }
            assert!(d.trace(&s, &catalog, &historical).is_ok());
            if sensitive {
                let u = s.unit("source").unwrap();
                let t = crate::geometry::find_target(&s, "victim").unwrap();
                let range = crate::stats::stats(&s, u, &catalog).range;
                let expected = Queries::default()
                    .attacks
                    .directions(&s, u, &t, range, false);
                assert!(expected.len() > 1);
                assert_eq!(
                    directions
                        .iter()
                        .map(|d| d.as_deref().unwrap())
                        .collect::<Vec<_>>(),
                    expected
                );
            } else {
                assert_eq!(directions, [None]);
            }
        }
    }

    #[test]
    fn piercing_checks_later_hits_after_random_immunity() {
        for kind in ["3p", "9"] {
            let (catalog, mut state) = play_state(19);
            let source = place_unit(&mut state, kind, 1, 4., 6., "source", &catalog);
            source
                .equipment
                .push(crate::model::Kind::Text("u28".into()));
            if kind == "9" {
                source.mode = "attack".into();
                source.shots = 1.;
                source.attacked.push("old".into());
                place_unit(&mut state, "14", 2, 4., 8., "old", &catalog);
            }
            place_unit(&mut state, "17p", 2, 4., 7., "front", &catalog);
            let y = if kind == "9" { 9 } else { 8 };
            place_unit(&mut state, "14", 2, 4., y as f64, "rear", &catalog);
            let before = json!(state);
            let public = crate::runtime::public_view(&state, 1).unwrap();
            let s = public.position();
            let mut decoder = Decoder::new(s, &catalog).unwrap();
            let mut queue = vec![0];
            let mut short = false;
            while let Some(id) = queue.pop() {
                let front = decoder.front(s, &catalog, id).unwrap();
                if let Some(command) = front.command {
                    if command.kind != "attack" {
                        continue;
                    }
                    short |= command.path.as_ref().is_some_and(|p| p.len() == 2);
                    for roll in [0., 0.99] {
                        let (result, _) = crate::chance::using(&[roll], None, || {
                            crate::command::apply_runtime(&state, &command, &catalog)
                        });
                        result.unwrap_or_else(|e| panic!("{kind} {} {roll} {e:?}", json!(command)));
                    }
                } else {
                    assert!(!front.children.is_empty(), "前缀没有合法后继: {kind} {id}");
                    queue.extend(front.children);
                }
            }
            assert!(short, "应当仍能只打前排");
            assert_eq!(json!(state), before);
        }
    }

    #[test]
    fn reforge_checks_both_sacrifices_before_random_draws() {
        let (catalog, mut s) = play_state(19);
        s.hands[1].push(serde_json::from_value(json!({"id":"card","kind":25})).unwrap());
        place_unit(&mut s, "u21", 1, 4., 6., "healer", &catalog);
        place_unit(&mut s, "u3", 2, 9., 10., "mage", &catalog);
        let hut = place_unit(&mut s, "u22", 1, 4., 7., "hut", &catalog);
        hut.hp = 5.;
        hut.max_hp = 10.;
        let mark = json!({"type":"mark","owner":2,"from":4,"until":6,"global":true});
        let cast: Command = serde_json::from_value(json!({
            "type":"cast", "cardId":"card", "mode":"double", "sacrificeIds":["healer","hut"]
        }))
        .unwrap();
        for marks in 1..=2 {
            s.unit_mut("hut")
                .unwrap()
                .effects
                .push(serde_json::from_value(mark.clone()).unwrap());
            let public = crate::runtime::public_view(&s, 1).unwrap();
            let view = public.position();
            let mut decoder = Decoder::new(view, &catalog).unwrap();
            assert_eq!(decoder.trace(view, &catalog, &cast).is_ok(), marks == 1);
            let mut reverse = cast.clone();
            reverse.sacrifice_ids.as_mut().unwrap().reverse();
            assert!(decoder.trace(view, &catalog, &reverse).is_ok());
        }
    }

    #[test]
    fn spent_hut_has_one_forced_step_and_accepts_old_board_coordinates() {
        for kind in ["citadel", "u22"] {
            let (catalog, mut s) = play_state(19);
            let hut = place_unit(&mut s, kind, 1, 4., 6., "hut", &catalog);
            hut.hp = 10.;
            hut.max_hp = 10.;
            let reaction = crate::model::Reaction::new("hut-spawn", hut, 0.);
            s.pending = vec![reaction.clone(), reaction];
            let mut spawn = Command::new("react");
            spawn.x = Some(5.);
            spawn.y = Some(7.);
            let skip = Command::new("react");
            let mut d = Decoder::new(&s, &catalog).unwrap();
            let path = d.trace(&s, &catalog, &spawn).unwrap();
            if kind == "citadel" {
                assert!(d.trace(&s, &catalog, &skip).is_err());
            } else {
                assert_ne!(path, d.trace(&s, &catalog, &skip).unwrap());
            }
            let next = crate::command::apply_runtime(&s, &spawn, &catalog).unwrap();
            assert!(next.unit("hut").is_none());
            let mut d = Decoder::new(&next, &catalog).unwrap();
            let path = d.trace(&next, &catalog, &skip).unwrap();
            assert_eq!(d.trace(&next, &catalog, &spawn).unwrap(), path);
            for (id, _) in path {
                assert_eq!(d.front(&next, &catalog, id).unwrap().children.len(), 1);
            }
            spawn.x = Some(0.);
            assert!(d.trace(&next, &catalog, &spawn).is_err());
            spawn.x = None;
            assert!(d.trace(&next, &catalog, &spawn).is_err());
        }
    }

    #[test]
    fn hut_spawn_must_leave_a_legal_rush_step() {
        for guarded in [false, true] {
            let (catalog, mut s) = play_state(19);
            let runner = place_unit(&mut s, "u12p", 1, 4., 10., "runner", &catalog);
            runner.reserve.charge = 1.;
            runner.reserve.ready_charge = 1.;
            runner.reserve.charge_type = crate::model::ChargeMode::Move;
            place_unit(&mut s, "12", 2, 4., 6., "victim", &catalog);
            place_unit(&mut s, "u22", 2, 5., 6., "hut", &catalog);
            place_unit(&mut s, "24", 1, 3., 6., "left", &catalog);
            place_unit(&mut s, "24", 1, 4., 5., "up", &catalog);
            if guarded {
                place_unit(&mut s, "3", 2, 4., 13., "guard", &catalog);
            }
            let mut step = Command::new("move");
            step.unit_id = Some("runner".into());
            step.x = Some(4.);
            for y in (6..=9).rev() {
                step.y = Some(y as f64);
                s = crate::command::apply_runtime(&s, &step, &catalog).unwrap();
            }
            assert_eq!(s.pending[0].kind, "hut-spawn");
            let mut spawn = Command::new("react");
            spawn.x = Some(4.);
            spawn.y = Some(7.);
            let next = crate::command::apply_runtime(&s, &spawn, &catalog).unwrap();
            let mut after = Decoder::new(&next, &catalog).unwrap();
            assert_eq!(
                after.front(&next, &catalog, 0).unwrap().children.is_empty(),
                guarded
            );
            let view = crate::runtime::public_view(&s, 2).unwrap();
            let public = view.position();
            let mut decoder = Decoder::new(public, &catalog).unwrap();
            assert_eq!(decoder.trace(public, &catalog, &spawn).is_ok(), !guarded);
            decoder
                .trace(public, &catalog, &Command::new("react"))
                .unwrap();
            spawn.x = Some(6.);
            spawn.y = Some(6.);
            decoder.trace(public, &catalog, &spawn).unwrap();
        }
    }

    #[test]
    fn rush_decoder_checks_every_random_immunity_outcome() {
        for moves in [1.0, 2.0] {
            let (catalog, mut state) = play_state(19);
            let runner = place_unit(&mut state, "u12p", 1, 4.0, 6.0, "runner", &catalog);
            runner.mode = "move".into();
            runner.moves = moves;
            place_unit(&mut state, "17p", 2, 4.0, 7.0, "target", &catalog).hp = 30.0;
            let command: Command = serde_json::from_value(json!({
                "type":"move", "unitId":"runner", "x":4, "y":7
            }))
            .unwrap();
            let before = serde_json::to_value(&state).unwrap();
            let public = crate::runtime::public_view(&state, 1).unwrap();
            let mut decoder = Decoder::new(public.position(), &catalog).unwrap();
            assert_eq!(
                decoder.trace(public.position(), &catalog, &command).is_ok(),
                moves == 2.0,
            );
            for roll in [0.0, 0.99] {
                let (result, _) = crate::chance::using(&[roll], None, || {
                    crate::command::apply_runtime(&state, &command, &catalog)
                });
                assert_eq!(result.is_ok(), moves == 2.0 || roll == 0.99);
            }
            assert_eq!(serde_json::to_value(&state).unwrap(), before);
        }
    }
}
