//! 单测构造中间局面。正式 Web 与原生训练不含此入口。
use super::*;
use crate::{
    damage, geometry,
    model::{Kind, Unit, number},
    preparation, resolution, shrines, traits,
};
pub(super) fn apply(a: &mut Value, cat: &Catalog) -> Result<Value, String> {
    let mut s: State = parse(a[0].take())?;
    let args = &mut a[2].take();
    let mut ctx = resolution::Resolution::default();
    let mut result = Value::Null;
    match options::text(&a[1]) {
        "deploy" => {
            let id = format!("u{}", s.serial);
            resolution::deploy_unit(
                &mut s,
                &parse::<Kind>(args[0].take())?.key(),
                index(&args[1]),
                parse(args[2].take())?,
                args[3].as_str(),
                args[4] == true,
                cat,
                &mut ctx,
            );
            result = json!(id)
        }
        "damage" | "heal" | "kill" => {
            let t = geometry::find_target(&s, options::text(&args[0])).ok_or("目标不存在")?;
            let source = queries::source(&s, &args[2])?;
            match options::text(&a[1]) {
                "damage" => {
                    result = json!(
                        damage::damage(&mut s, &t, number(&args[1]), &source, cat, &mut ctx)
                            .map_err(error)?
                    )
                }
                "heal" => {
                    damage::heal(&mut s, &t, number(&args[1]), cat, &mut ctx).map_err(error)?
                }
                _ => damage::kill(&mut s, t.unit.as_ref().unwrap(), &source, cat, &mut ctx)
                    .map_err(error)?,
            }
        }
        "draw" => {
            result = json!(
                preparation::draw(&mut s, args[0] == true, None, cat, &mut ctx).map_err(error)?
            )
        }
        "clock" => shrines::capture_clock(&mut s),
        "rebuild" => shrines::rebuild(&mut s, cat, &mut ctx),
        "weapon" => {
            let mut u: Unit = parse(args[0].take())?;
            let k: Kind = parse(args[1].take())?;
            let without = u.max_hp
                - u.equipment
                    .iter()
                    .map(|k| cat.traits.weapon_health(k))
                    .sum::<f64>();
            traits::install_weapon(
                &mut u,
                &k,
                without,
                args.get(2).filter(|v| !v.is_null()),
                &cat.traits,
            );
            result = json!(u)
        }
        "seed" => {
            for i in 1..1_000_000 {
                s.rng = Some(i).into();
                let n = s.random(false).map_err(error)?;
                if n >= number(&args[0]) && n < number(&args[1]) {
                    return Ok(json!({"result":i}));
                }
            }
            return Err("未找到种子".into());
        }
        _ => return Err("未知夹具操作".into()),
    }
    Ok(json!({"state":s,"result":result}))
}
