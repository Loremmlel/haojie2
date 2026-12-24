//! 仅为合法候选预留比较机会。路径被切断不表示敌人必然失去其他进攻方式。
use super::Decoder;
use crate::geometry::{base_id, cell_iter, distance, find_target, inside};
use crate::model::{Catalog, Point, State, Unit};

struct Line<'a> {
    source: &'a Unit,
    range: f64,
    cells: Vec<Point>,
    // 针对该敌方攻击源预建的阻挡格引用计数，支持内层原地试放/移走，免去 State::fork。
    blocker_counts: [u8; 117],
}

#[inline]
fn cell_index(p: Point) -> usize {
    (p.y as usize - 1) * 9 + p.x as usize - 1
}

#[inline]
fn adjust_footprint(counts: &mut [u8; 117], at: Point, size: f64, delta: i8) {
    let span = size as usize;
    for dy in 0..span {
        for dx in 0..span {
            let p = Point {
                x: at.x + dx as f64,
                y: at.y + dy as f64,
            };
            if inside(p) {
                let c = &mut counts[cell_index(p)];
                *c = if delta > 0 {
                    c.saturating_add(1)
                } else {
                    c.saturating_sub(1)
                };
            }
        }
    }
}

/// 仅判定敌方单位 source 在给定阻挡计数网格下是否仍能于 range 步内到达己方基地 base_cell。
fn has_attack_path_to_base(
    source: &Unit,
    base_cell: usize,
    limit: f64,
    counts: &[u8; 117],
) -> bool {
    let mut visited = [false; 117];
    let mut depth = [0u8; 117];
    let mut queue = [0usize; 117];
    let mut tail = 0usize;
    for p in cell_iter(source, source.at()) {
        if !inside(p) {
            continue;
        }
        let cell = cell_index(p);
        if cell == base_cell {
            return true;
        }
        if !visited[cell] {
            visited[cell] = true;
            queue[tail] = cell;
            tail += 1;
        }
    }
    let mut head = 0usize;
    while head < tail {
        let cell = queue[head];
        head += 1;
        let d = depth[cell];
        if f64::from(d) >= limit {
            continue;
        }
        let x = cell % 9;
        let y = cell / 9;
        let neighbors = [
            (y + 1 < 13).then_some(cell + 9),
            (y > 0).then_some(cell.wrapping_sub(9)),
            (x > 0).then_some(cell.wrapping_sub(1)),
            (x + 1 < 9).then_some(cell + 1),
        ];
        for next in neighbors.into_iter().flatten() {
            if next == base_cell {
                return true;
            }
            if !visited[next] && counts[next] == 0 {
                visited[next] = true;
                depth[next] = d + 1;
                queue[tail] = next;
                tail += 1;
            }
        }
    }
    false
}

impl Decoder {
    pub(super) fn blocking_paths(
        &mut self,
        s: &State,
        catalog: &Catalog,
    ) -> Result<Vec<Vec<usize>>, String> {
        let actor = s.active;
        let base_key = base_id(actor);
        let Some(base) = find_target(s, base_key) else {
            return Ok(vec![]);
        };
        let base_cell = cell_index(base.at);
        let mut lines = vec![];
        for u in &s.units {
            if u.side() != 3 - actor || !u.live() || u.piercing() {
                continue;
            }
            let linked = s
                .siphons
                .iter()
                .any(|v| v.source_id == u.id && v.from_id == base_key);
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
            if let Some(cells) = self
                .queries
                .attacks
                .path(s, u, &base, stats.range, None, false)
                && cells.len() > 2
            {
                let mut blocker_counts = [0u8; 117];
                for v in s.pieces() {
                    if v.id != u.id && v.id != base.id && v.side() != u.owner {
                        adjust_footprint(&mut blocker_counts, v.at(), v.size, 1);
                    }
                }
                lines.push(Line {
                    source: u,
                    range: stats.range,
                    cells,
                    blocker_counts,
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
                'found: for line in &mut lines {
                    let mover_blocks = mover.is_some_and(|m| {
                        m.id != line.source.id
                            && m.id != base.id
                            && m.side() != line.source.owner
                    });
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
                            let target_at = Point { x, y };
                            if let Some(m) = mover {
                                if mover_blocks {
                                    adjust_footprint(&mut line.blocker_counts, m.at(), size, -1);
                                    adjust_footprint(&mut line.blocker_counts, target_at, size, 1);
                                }
                            } else {
                                // 新部署实体归属 actor（或中立 0），均异于 line.source.owner（3 - actor）。
                                adjust_footprint(&mut line.blocker_counts, target_at, size, 1);
                            }
                            let blocked = !has_attack_path_to_base(
                                line.source,
                                base_cell,
                                line.range,
                                &line.blocker_counts,
                            );
                            if let Some(m) = mover {
                                if mover_blocks {
                                    adjust_footprint(&mut line.blocker_counts, target_at, size, -1);
                                    adjust_footprint(&mut line.blocker_counts, m.at(), size, 1);
                                }
                            } else {
                                adjust_footprint(&mut line.blocker_counts, target_at, size, -1);
                            }
                            if blocked {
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
