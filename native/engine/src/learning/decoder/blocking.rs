//! 仅为合法候选预留比较机会。路径被切断不表示敌人必然失去其他进攻方式。
use super::Decoder;
use crate::geometry::{attack_path, cell_iter, distance, find_target};
use crate::model::{Catalog, Point, State, Unit};

struct Line<'a> {
    source: &'a Unit,
    range: f64,
    cells: Vec<Point>,
}

impl Decoder {
    pub(super) fn blocking_paths(
        &mut self,
        s: &State,
        catalog: &Catalog,
    ) -> Result<Vec<Vec<usize>>, String> {
        let actor = s.active;
        let base_id = format!("base-{actor}");
        let Some(base) = find_target(s, &base_id) else {
            return Ok(vec![]);
        };
        let mut lines = vec![];
        for u in &s.units {
            if u.side() != 3 - actor || !u.live() || u.piercing() {
                continue;
            }
            let linked = s
                .siphons
                .iter()
                .any(|v| v.source_id == u.id && v.from_id == base_id);
            let stats = self.queries.attributes(s, u, catalog);
            // 下一手仍处于冰冻或眩晕的单位不能直接开火。持续虹吸不受操作锁限制。
            let disabled = u.effects.iter().any(|e| {
                let next = s.ply + 1. + if e.global == Some(true) { 0. } else { u.offset };
                matches!(e.kind.as_str(), "freeze" | "stun") && e.from <= next && e.until > next
            });
            if (!linked && (stats.attack <= 0. || disabled))
                || !cell_iter(u, u.at()).any(|p| distance(p, base.at) <= stats.range)
            {
                continue;
            }
            if let Some(cells) = attack_path(s, u, &base, stats.range, None, false)
                && cells.len() > 2
            {
                lines.push(Line {
                    source: u,
                    range: stats.range,
                    cells,
                });
            }
        }
        if lines.is_empty() {
            return Ok(vec![]);
        }
        let sources = self.front(s, catalog, 0)?;
        let mut paths = vec![];
        // 先看手牌，再看已有单位。只校验与现有攻击路径相交的锚点，最多两个不同来源。
        for deploy in [true, false] {
            for (&source, src) in sources.children.iter().zip(&sources.commands) {
                let mover = src.unit_id.as_deref().and_then(|id| s.unit(id));
                let size = if deploy {
                    let Some(card) = crate::preparation::card(s, src) else {
                        continue;
                    };
                    let d = catalog.by_kind(&card.kind);
                    if d.spell.is_some() || d.weapon.is_some() || d.aura {
                        continue;
                    }
                    d.size.unwrap_or(1.)
                } else {
                    let Some(u) = mover else { continue };
                    if u.runner()
                        || !lines.iter().any(|l| {
                            l.cells
                                .iter()
                                .any(|p| cell_iter(u, u.at()).any(|q| distance(*p, q) <= 1.))
                        })
                    {
                        continue;
                    }
                    u.size
                };
                let actions = self.front(s, catalog, source)?;
                let Some((&action, _)) =
                    actions
                        .children
                        .iter()
                        .zip(&actions.commands)
                        .find(|(_, c)| {
                            if deploy {
                                c.kind == "deploy" && c.charge != Some(true)
                            } else {
                                c.kind == "move"
                            }
                        })
                else {
                    continue;
                };
                let points = self.front(s, catalog, action)?;
                let mut projected = None;
                'found: for line in &lines {
                    for p in line.cells[1..line.cells.len() - 1].iter().rev() {
                        for (idx, cmd) in points.commands.iter().enumerate() {
                            let Some((x, y)) = cmd.x.zip(cmd.y) else {
                                continue;
                            };
                            if !(0.0..size).contains(&(p.x - x))
                                || !(0.0..size).contains(&(p.y - y))
                            {
                                continue;
                            }
                            // 只投影占位，用规则引擎的寻路排除能绕行的假阻挡。
                            let board = projected.get_or_insert_with(|| {
                                let mut view = s.fork();
                                if deploy {
                                    let mut ghost = crate::resolution::template(
                                        s,
                                        &crate::preparation::card(s, src).unwrap().kind.key_ref(),
                                        actor,
                                        Point { x, y },
                                        "block-preview",
                                        catalog,
                                    );
                                    ghost.size = size;
                                    view.units.push(ghost);
                                }
                                view
                            });
                            let u = if let Some(m) = mover {
                                board.unit_mut(&m.id).unwrap()
                            } else {
                                board.units.last_mut().unwrap()
                            };
                            u.x = x;
                            u.y = y;
                            if attack_path(board, line.source, &base, line.range, None, false)
                                .is_none()
                            {
                                paths.push(vec![source, action, points.children[idx]]);
                                if paths.len() == 2 {
                                    return Ok(paths);
                                }
                                break 'found;
                            }
                        }
                    }
                }
            }
            if !paths.is_empty() {
                break;
            }
        }
        Ok(paths)
    }
}
