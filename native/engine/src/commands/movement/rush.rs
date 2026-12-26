//! 付费冲撞和免费弹出共用碰撞、排队与操作的结束时机。
use super::{Prepared, can_enter, consume, finish};
use crate::damage::{Source, damage};
use crate::geometry::{Target, distance, empty_for, neighbors, targets};
use crate::model::{Catalog, Command, Failure, Point, Reaction, State, Unit, ensure};
use crate::resolution::{Resolution, normalize_guards};
use serde_json::json;

fn reachable_exit(s: &State, u: &Unit, steps: f64, catalog: &Catalog) -> bool {
    let mut queue = vec![(u.at(), 0)];
    let mut seen = vec![u.at()];
    let mut i = 0;
    while i < queue.len() {
        let (p, n) = queue[i];
        i += 1;
        let mut moved = u.clone();
        moved.x = p.x;
        moved.y = p.y;
        if empty_for(s, &moved, catalog) {
            return true;
        }
        if n as f64 >= steps {
            continue;
        }
        for next in neighbors(p) {
            if !seen.contains(&next) && can_enter(s, u, next, catalog) {
                seen.push(next);
                queue.push((next, n + 1));
            }
        }
    }
    false
}
fn collision(s: &State, u: &Unit, to: Point) -> Option<Target> {
    targets(s).into_iter().find(|t| {
        t.id != u.id
            && t.unit
                .as_ref()
                .map(|v| v.side() != u.owner)
                .unwrap_or(t.owner != u.owner)
            && t.footprint().contains(&to)
    })
}

enum Step {
    Move,
    Bounce,
}

fn advance(
    s: &mut State,
    mut u: Unit,
    to: Point,
    step: Step,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let paid = matches!(step, Step::Move);
    let target = collision(s, &u, to);
    let text = if paid { "冲撞" } else { "免费弹出" };
    ctx.emit(s, json!({"type":"move","from":u.actor_event(),"to":to,"unitId":u.id,"owner":u.owner,"text":text}), None);
    u.x = to.x;
    u.y = to.y;
    if paid {
        u.moves -= 1.0;
    }
    *s.unit_mut(&u.id).unwrap() = u.clone();
    if let Some(t) = &target {
        damage(s, t, 30.0, &Source::new(&u, "collision"), catalog, ctx)?;
    }
    // 碰撞可能触发离场、反伤或易主，后续只读取此时仍在场的实例。
    let Some(u) = s.unit(&u.id).cloned() else {
        return Ok(());
    };
    let empty = empty_for(s, &u, catalog);
    let bounce = match step {
        Step::Move => u.has("u12") && target.is_some(),
        Step::Bounce => target.is_some() || !empty,
    };
    if bounce {
        s.enqueue_reaction(Reaction::new("bounce", &u, 30.0));
        if !paid {
            return Ok(());
        }
    } else if paid {
        ensure(
            empty || (u.moves > 0.0 && reachable_exit(s, &u, u.moves, catalog)),
            "剩余移动次数无法返回空地，不能进行这次冲撞。",
        )?;
    }
    // 最后一撞清空原格时可能已在弹出前结算，旧档的非移动模式同样不得再扣操作。
    if u.mode == "move" && u.moves == 0.0 && empty {
        let u = s.unit_mut(&u.id).unwrap();
        finish(u);
        if u.weapon("u16") {
            u.bonus_attacks += 1.0;
        }
    }
    Ok(())
}

/// 冲撞逐格执行，占位必须保证剩余步数内可离开；碰撞与弹出反应保留相同预算。
/// 路径准备只读，实际伤害和随机只写副本；任何失败都保留调用方旧局面。
pub(super) fn move_runner(
    s: &mut State,
    prepared: Prepared,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let to = prepared.to;
    let starting = prepared.source.starting;
    let charged = prepared.source.charge;
    let mut u = prepared.source.unit;
    if starting {
        u.mode = "move".into();
        u.shots = 0.0;
    }
    u.moves = prepared.source.moves;
    normalize_guards(s);
    ctx.facts = ctx
        .presentation_enabled()
        .then(|| json!({"actor":u.actor_event(),"action":"rush"}));
    if starting {
        consume(&mut u, charged.as_ref().unwrap(), catalog);
    }
    let result = advance(s, u, to, Step::Move, catalog, ctx);
    ctx.facts = None;
    result
}

pub(crate) fn bounce(
    s: &mut State,
    id: &str,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let Some(u) = s.unit(id).cloned() else {
        return Ok(());
    };
    let to = crate::shrines::point(c)?;
    ensure(
        distance(u.at(), to) == 1.0 && can_enter(s, &u, to, catalog),
        "必须向四向相邻合法格弹出，不能越界或使大体型重叠。",
    )?;
    advance(s, u, to, Step::Bounce, catalog, ctx)
}
