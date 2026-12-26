//! 界面读取当前实体或预览用的独立投影。传入实体标识时直接借用槽内数据。
use super::*;
use crate::model::{Kind, Point, Unit, number};
use crate::{
    abilities, attack_profile, combat, damage, firelord, geometry as g, movement,
    preparation as prep, reactions, resolution, shrines, spells, stats, synthesis, traits,
};
use options::text;

fn unit(s: &State, v: &Value) -> Result<Unit, String> {
    if let Some(id) = v.as_str() {
        return s
            .unit(id)
            .cloned()
            .ok_or_else(|| format!("找不到实体 {id}"));
    }
    parse(v.clone())
}
fn target(s: &State, v: &Value) -> Result<g::Target, String> {
    if let Some(id) = v.as_str() {
        return g::find_target(s, id).ok_or_else(|| format!("找不到目标 {id}"));
    }
    if let Some(u) = v.get("unit") {
        return Ok(g::Target::from(&unit(s, u)?));
    }
    if v.get("id").is_some() {
        return Ok(g::Target {
            id: text(&v["id"]).into(),
            owner: index(&v["owner"]),
            at: parse(v.clone())?,
            unit: None,
        });
    }
    Ok(g::point_target(parse(v.clone())?))
}
fn action(a: options::Action) -> Value {
    let id = a.id.split(':').next().unwrap();
    let range = !matches!(
        id,
        "giant" | "superhook" | "cast" | "equip" | "reforge-two" | "reflect" | "death-shot"
    );
    let steps: Vec<_> = a.steps.iter().map(|step| if step.kind == "target" { json!({"kind":"target","range":range,"relation":step.relation,"field":step.field,"unitOnly":step.unit_only}) } else { json!({"kind":step.kind}) }).collect();
    json!({"id":a.id,"command":a.command,"free":a.free,"steps":steps})
}
pub(super) fn source(s: &State, v: &Value) -> Result<damage::Source, String> {
    let mut source = damage::Source::effect(
        index(&v["owner"]),
        match text(&v["kind"]) {
            "spell" => "spell",
            "attack" => "attack",
            "status" => "status",
            "skill" => "skill",
            "expire" => "expire",
            "sacrifice" => "sacrifice",
            _ => "effect",
        },
    );
    if let Some(u) = v.get("unit") {
        source.unit = Some(unit(s, u)?)
    }
    Ok(source)
}
pub(super) fn read(
    op: &str,
    s: &State,
    q: &mut Queries,
    mut a: Value,
    cat: &Catalog,
) -> Result<Value, String> {
    let first = || unit(s, &a[0]);
    let kind = || parse::<Kind>(a[0].clone());
    let point = || parse::<Point>(a[1].clone());
    let limit = || number(&a[2]);
    let pierce = || a[3] == true;
    let rows =
        |actions: Vec<options::Action>| Value::Array(actions.into_iter().map(action).collect());
    let output = match op {
        "partial" => json!(partial(s, q, a, cat)?),
        "isReaction" => json!(options::known_reaction(text(&a[0]))),
        "classification" => {
            let kind = kind()?;
            let d = cat.get_kind(&kind).ok_or("未知棋子")?;
            let u = resolution::template(s, &kind.key(), 1, Point { x: 1., y: 1. }, "preview", cat);
            json!({"deploy":d.deployable(),"neutral":u.side()==0})
        }
        "commands" => json!(crate::model::COMMANDS),
        "turn" => json!(options::turn_commands()),
        "template" => {
            let mut u = resolution::template(s, &kind()?.key(), index(&a[1]), parse(a[3].clone())?, text(&a[4]), cat);
            u.born = limit();
            json!(u)
        }
        "rows" => json!(g::deployment_rows(s, index(&a[0]))),
        "stats" => {
            let u = first()?;
            let st = stats::stats(s, &u, cat);
            json!({"attack":st.attack,"range":st.range,"actions":st.actions,"remaining":st.remaining,"move":st.movement,"operationLimit":st.operation_limit,"operationsLeft":st.operations_left,"frozen":st.frozen,"stunned":st.stunned,"sleeping":st.sleeping})
        }
        "reset" => {
            let mut u = first()?;
            resolution::reset_unit(number(&a[1]), &mut u);
            json!(u)
        }
        "sages" => {
            let mut ids = vec![];
            stats::sage_sources(s, &first()?, cat, Some(&mut q.attacks), |u| ids.push(u.id.clone()));
            json!(ids)
        }
        "counter" => json!(spells::can_counter(s, &first()?)),
        "revive" => json!(abilities::revivable(s, &a[0], Some(index(&a[1])), cat)),
        "unitActions" => {
            let u = first()?;
            rows(options::unit_actions(s, &u, cat, &stats::stats(s, &u, cat)))
        }
        "cardActions" => rows(options::card_actions(s, &parse(a[0].take())?, cat)),
        "reaction" => options::reaction_action(s).map(action).unwrap_or_default(),
        "actionError" => {
            let spec = options::Action {
                id: text(&a[0]).to_owned().into(),
                command: parse(a[1].take())?,
                free: a[2] == true,
                steps: Default::default(),
                materials: vec![],
                chosen: vec![],
            };
            json!(options::action_error(s, &spec, cat, q))
        }
        "canSkip" => json!(options::can_skip_reaction(s, cat)),
        "hut" => json!(reactions::hut_points(s, &parse(a[0].take())?, cat)),
        "pull" => json!(reactions::pull(s, &parse(a[0].take())?, cat).map(|v| v.2)),
        "clock" => json!(s.pending.is_empty() && shrines::prepare_clock(s, &parse(json!({"type":"clock","targetId":a[0]}))?, cat).is_ok()),
        "transit" => json!(movement::transit(s, cat)),
        "empty" => {
            let mut u = first()?;
            let p = point()?;
            u.x = p.x;
            u.y = p.y;
            json!(g::empty_for(s, &u, cat))
        }
        "place" | "places" => {
            let u = first()?;
            let mut view;
            let pos = if let Some(ignore) = a[3].as_array().filter(|x| !x.is_empty()) {
                view = s.fork();
                view.units.retain(|u| !ignore.iter().any(|id| id == &u.id));
                &view
            } else {
                s
            };
            let place = |p| if a[2] == true { g::can_deploy(pos, &u, p, cat) } else { g::can_place(pos, &u, p, cat) };
            if op == "places" { json!(g::all_cells().map(place).collect::<Vec<_>>()) } else { json!(place(point()?)) }
        }
        "landmark" => json!(cat.by_kind(&kind()?).landmark.as_ref().is_some_and(|r| point().is_ok_and(|at| g::landmark_square(r, at)))),
        "move" => json!(g::movement_path(s, &first()?, point()?, limit(), pierce(), cat)),
        "moveField" => {
            let u = first()?;
            let field = g::MovementField::new(&u, number(&a[1]), a[2] == true, |p| g::can_place(s, &u, p, cat));
            json!(g::all_cells().map(|p| field.path(p)).collect::<Vec<_>>())
        }
        "pointField" => {
            let field = g::PointAttackQuery::new(s, &first()?, number(&a[1]));
            json!(g::all_cells().map(|p| field.has(p)).collect::<Vec<_>>())
        }
        "path" => json!(q.attacks.path(s, &first()?, &target(s, &a[1])?, limit(), a[4].as_str(), pierce())),
        "routes" => json!(q.attacks.routes(s, &first()?, &target(s, &a[1])?, limit(), pierce())),
        "sensitive" => json!(g::direction_sensitive(&first()?, &target(s, &a[1])?)),
        "top" => json!(g::top_target(s, &target(s, &a[0])?, cat)),
        "expand" => json!(g::expansion_anchors(s, &first()?, cat)),
        "validPath" => json!(g::valid_attack_route(&first()?, &parse::<Vec<Point>>(a[1].clone())?, limit())),
        "hits" => json!(g::piercing_targets(s, &first()?, &parse::<Vec<Point>>(a[1].clone())?, cat).into_iter().map(|(t, p)| (t.id, p)).collect::<Vec<_>>()),
        "guard" => {
            let u = first()?;
            let used = u.extra.get("guardSourceIds").and_then(Value::as_array);
            json!(resolution::guards(s, &u, cat, true).iter().map(|v| (&v.id, used.map_or(u.guard_used, |ids| ids.iter().any(|id| id == &v.id)))).collect::<Vec<_>>())
        }
        "legacyGuards" => {
            let mut copy = s.fork();
            resolution::normalize_guards(&mut copy);
            json!(copy.units.iter().map(|u| u.extra.get("guardSourceIds")).collect::<Vec<_>>())
        }
        "ward" => json!(resolution::ward_covers(s, &first()?, &target(s, &a[1])?, cat)),
        "fire" => firelord::strike(s, &first()?, &cat.combat)
            .map(|strike| {
                let ids = strike.victims.iter().map(|v| &v.id).collect::<Vec<_>>();
                json!({"target":strike.target,"impact":strike.impact,"primary":ids[..strike.primary],"splash":ids[strike.primary..],"area":strike.area})
            })
            .unwrap_or_default(),
        "canReroll" => json!(prep::can_reroll(s, &first()?)),
        "reroll" => json!(prep::reroll_commands(s, &parse(a[0].take())?, cat)),
        "pool" => json!(prep::summon_pool(&parse(a[0].take())?, cat)),
        "commandPool" => json!(options::pool(s, &parse(a[0].take())?, cat)),
        "choose" => json!(prep::choice_slot(s, index(&a[0])).is_some()),
        "materials" | "destinations" | "placement" => {
            let r = cat.recipes.iter().find(|r| r["id"] == a[0]).ok_or("未知配方")?;
            if op == "materials" {
                return Ok(json!(synthesis::materials(s, r)));
            }
            let ids: Vec<String> = parse(a[1].take())?;
            if op == "placement" {
                let mut view = s.fork();
                view.phase = "synthesis".into();
                view.pending.clear();
                let c = parse(json!({"type":"synthesize","recipeId":r["id"],"materialIds":ids,"x":a[2]["x"],"y":a[2]["y"]}))?;
                json!(synthesis::synthesize(&mut view, &c, cat, &mut resolution::Resolution::default()).is_ok())
            } else {
                json!(synthesis::destinations(s, r, &ids, cat))
            }
        }
        "bonus" => json!(damage::damage_bonus(s, &source(s, &a[0])?, cat)),
        "healingBlocked" => json!(s.aura(3 - index(&a[0]), "s11")),
        "profile" => {
            let damage = number(&a[1]);
            if a[3] == true {
                return Ok(json!({"packets":[{"damage":damage,"probability":1}]}));
            }
            let p = attack_profile::attack_profile(&cat.combat, &kind()?, damage, limit(), a[4] == true);
            let mut out = json!({});
            if let Some(cuts) = p.cuts() {
                out["cuts"] = json!(cuts)
            }
            out["packets"] = Value::Array(p.packets().map(|packet| json!({"damage":packet.damage,"probability":packet.probability})).collect());
            out
        }
        "effectAmount" => json!(first()?.attack_effect_amount(&parse(a[1].clone())?)),
        "counterChance" => json!(spells::counter_chance(&first()?, cat)),
        "friendly" => json!(cat.traits.friendly(&first()?, &unit(s, &a[1])?, cat)),
        "traits" => {
            let u = first()?;
            json!({"signed":cat.traits.signed(&u),"healing":combat::healing_attack(&u,cat),"piercing":u.piercing(),"immune":cat.traits.hook_immune(&u),"runner":u.runner(),"refusesConversion":u.has("5")})
        }
        "consume" => {
            let mut u = first()?;
            movement::consume(&mut u, &parse(a[1].clone())?, cat);
            json!(u)
        }
        "reserve" => json!(movement::reserve(&first()?, &parse(a[1].clone())?, cat)),
        _ => return Err(format!("未知查询 {op}")),
    };
    Ok(output)
}

// 多步操作只筛选下一项，最后一步始终执行正式预检。
fn partial(s: &State, q: &mut Queries, mut a: Value, cat: &Catalog) -> Result<bool, String> {
    let c: Command = parse(a[0].take())?;
    let action = text(&a[1]).split(':').next().unwrap();
    let u = c.unit_id.as_deref().and_then(|id| s.unit(id));
    if action == "dash" {
        let p: Point = parse(a[3].take())?;
        return Ok(u.is_some_and(|u| g::movement_path(s, u, p, 6., false, cat).is_some()));
    }
    let Some(target) = a[2].as_str().and_then(|id| g::find_target(s, id)) else {
        return Ok(false);
    };
    if action == "attack" {
        let mut complete = c;
        complete.target_id = Some(target.id.into());
        return Ok(matches!(
            q.inspect(s, &complete, cat),
            Ok(()) | Err(Failure::Uncertain)
        ));
    }
    if action == "reforge-two" {
        return Ok(target
            .unit
            .as_ref()
            .is_some_and(|v| spells::reforge_material(v, s.active))
            && !c.sacrifice_ids.iter().flatten().any(|id| id == &target.id));
    }
    let Some(u) = u else { return Ok(false) };
    if action == "giant" {
        return Ok(target.id != u.id
            && target
                .unit
                .as_ref()
                .is_some_and(|t| !g::expansion_anchors(s, t, cat).is_empty()));
    }
    let side = target.unit.as_ref().map_or(target.owner, Unit::side);
    if action == "hook" && side == u.owner || action == "sacrifice" && side != u.owner {
        return Ok(false);
    }
    Ok(options::skill_target(s, &c, action, &target, cat, q))
}
