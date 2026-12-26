//! 配方由 TS 初始化注入。材料移除不是死亡，先在独立视图校验落点，再原子提交。
use crate::geometry::can_deploy;
use crate::model::{Catalog, Command, Failure, Point, State, ensure};
use crate::preparation::{hand, hand_mut, kind};
use crate::resolution::{Resolution, deploy_unit, template};
use serde_json::{Value, json};

pub fn materials(s: &State, recipe: &Value) -> Vec<String> {
    if recipe["id"] == "laoqian" && s.aura(s.active, "laoqian") {
        return vec![];
    }
    if recipe["source"] == "board" {
        s.units
            .iter()
            .filter(|u| u.kind == kind(&recipe["material"]) && u.side() == s.active)
            .map(|u| u.id.clone())
            .collect()
    } else {
        hand(s)
            .iter()
            .filter(|c| {
                c.kind == kind(&recipe["material"])
                    && c.expires_at.is_none_or(|v| v > s.turns[s.active])
            })
            .map(|c| c.id.clone())
            .collect()
    }
}
pub fn available(s: &State, catalog: &Catalog) -> bool {
    catalog.recipes.iter().any(|r| materials(s, r).len() >= 3)
}
/// 与规则结算共用材料资格和部署几何；这里只返回材料移除后的落点，不修改输入。
pub fn destinations(s: &State, recipe: &Value, ids: &[String], catalog: &Catalog) -> Vec<Point> {
    let valid = materials(s, recipe);
    if ids.len() != 3
        || ids.iter().collect::<std::collections::HashSet<_>>().len() != 3
        || ids.iter().any(|id| !valid.contains(id))
    {
        return vec![];
    }
    // 对应 TS 的材料移除浅视图；几何查询不修改共享实体或冷字段。
    let mut view = s.fork();
    if recipe["source"] == "board" {
        view.units.retain(|u| !ids.contains(&u.id));
    }
    let result = kind(&recipe["result"]).key();
    if catalog[&result].aura {
        return vec![];
    }
    let ghost = template(
        s,
        &result,
        s.active,
        Point { x: 0.0, y: 0.0 },
        "preview",
        catalog,
    );
    crate::geometry::all_cells()
        .filter(|p| can_deploy(&view, &ghost, *p, catalog))
        .collect()
}
pub fn synthesize(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    ensure(
        s.phase == "synthesis" && s.pending.is_empty(),
        "合成仅限己方回合开始的合成窗口。",
    )?;
    // 旧命令只替代配方与材料来源，共用同一份合成准备和结算。
    let (recipe_id, material_ids) = if c.kind == "craft" {
        (Some("firelord"), c.card_ids.as_deref())
    } else {
        (c.recipe_id.as_deref(), c.material_ids.as_deref())
    };
    let recipe = catalog
        .recipes
        .iter()
        .find(|r| r["id"].as_str() == recipe_id)
        .ok_or(Failure::Invalid("请选择有效的合成配方。"))?;
    let ids = material_ids.unwrap_or(&[]);
    let result = kind(&recipe["result"]).key();
    let aura = catalog[&result].aura;
    let point = if aura {
        Point { x: 0.0, y: 0.0 }
    } else {
        crate::shrines::point(c)?
    };
    let valid = materials(s, recipe);
    let mut view = s.fork();
    if recipe["source"] == "board" {
        view.units.retain(|u| !ids.contains(&u.id));
    }
    let ghost = template(s, &result, s.active, point, "preview", catalog);
    ensure(
        ids.len() == 3
            && ids.iter().collect::<std::collections::HashSet<_>>().len() == 3
            && ids.iter().all(|id| valid.contains(id))
            && (aura || can_deploy(&view, &ghost, point, catalog)),
        "需要3个不同的合法材料，以及移除材料后己方召唤区域内的合法落点。",
    )?;
    if recipe["source"] == "board" {
        s.units.retain(|u| !ids.contains(&u.id));
        s.siphons.retain(|l| {
            [&l.source_id, &l.from_id, &l.to_id]
                .iter()
                .all(|k| !ids.iter().any(|id| *k == id))
        });
        s.ice_marks.retain(|m| !ids.contains(&m.source_id));
    } else {
        hand_mut(s).retain(|c| !ids.contains(&c.id));
    }
    if result == "laoqian" {
        s.auras_mut(s.active).push(crate::model::Aura {
            kind: kind(&recipe["result"]),
            used_ply: Default::default(),
            parity: Default::default(),
            extra: Default::default(),
        });
        ctx.emit(
            s,
            json!({"type":"skill","owner":s.active,"text":"合成 · 牢千K"}),
            Some("3名改判小法师合成永久自选召唤光环牢千K".into()),
        );
    } else {
        let id = format!("u{}", s.serial);
        deploy_unit(s, &result, s.active, point, None, false, catalog, ctx);
        let u = s.unit(&id).unwrap();
        ctx.emit(s,json!({"type":"skill","action":"buff","to":u.actor_event(),"unitId":id,"owner":s.active,"text":format!("合成 · {}",catalog[&result].name)}),Some(format!("3个{}合成为{}",catalog[&kind(&recipe["material"]).key()].name,catalog[&result].name)));
    }
    if !available(s, catalog) {
        s.phase = "summon".into();
    }
    Ok(())
}
