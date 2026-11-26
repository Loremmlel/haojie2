//! 召唤、部署与准备操作的等价移植。只消费初始化注入的图鉴/编号池，不维护第二份数值表。
//! 所有支付、随机数和卡牌变化发生在命令副本上；失败或预检遇随机边界时整条命令丢弃。
use crate::geometry::can_deploy;
use crate::model::{
    Card, Catalog, Command, Failure, Kind, Point, State, ensure, extra_number, number,
};
use crate::movement::{actor, finish, movement_stats, reserve, sync};
use crate::resolution::{Resolution, deploy_unit, normalize_guards, template, terminal};
use serde_json::{Value, json};
use std::rc::Rc;

pub fn hand(s: &State) -> &[Card] {
    &s.hands[s.active]
}
pub fn hand_mut(s: &mut State) -> &mut Vec<Card> {
    &mut s.hands[s.active]
}
pub fn card(s: &State, c: &Command) -> Option<Card> {
    hand(s)
        .iter()
        .find(|v| Some(v.id.as_str()) == c.card_id.as_deref())
        .cloned()
}
pub fn kind(v: &Value) -> Kind {
    if let Some(s) = v.as_str() {
        Kind::Text(s.into())
    } else {
        Kind::Number(
            v.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .expect("规范局面的卡牌编号"),
        )
    }
}
pub fn remove_card(s: &mut State, card: &Card) {
    hand_mut(s).retain(|v| v.id != card.id);
}
pub fn pay(s: &mut State, cost: f64, message: &'static str) -> Result<(), Failure> {
    let heads = &mut s.heads[s.active];
    ensure(*heads >= cost, message)?;
    *heads -= cost;
    Ok(())
}
fn chosen(s: &mut State, k: &Kind, ultimate: bool, catalog: &Catalog) -> Result<(), Failure> {
    let ply = s.ply;
    let aura = s
        .auras
        .as_mut()
        .and_then(|a| a[s.active].iter_mut().find(|v| v.kind.is("laoqian")));
    let aura = aura
        .filter(|a| a.used_ply != Some(ply))
        .ok_or(Failure::Invalid(
            "本回合牢千K自选召唤已使用，或尚未获得光环。",
        ))?;
    ensure(
        catalog.pools[if ultimate { "ultimate" } else { "normal" }].contains(k),
        "自选结果必须属于本次召唤的来源池。",
    )?;
    aura.used_ply = Some(ply).into();
    Ok(())
}
/// 每次完整抽取含派生变体和克隆整批；预检在第一次真正需要随机数时停止。
pub fn draw(
    s: &mut State,
    ultimate: bool,
    selected: Option<&Kind>,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<Vec<Card>, Failure> {
    if let Some(k) = selected {
        chosen(s, k, ultimate, catalog)?;
    }
    let pool = &catalog.pools[if ultimate { "ultimate" } else { "normal" }];
    let mut k = if let Some(k) = selected {
        k.clone()
    } else {
        let cuts: Vec<_> = (0..=pool.len())
            .map(|i| i as f64 / pool.len() as f64)
            .collect();
        pool[(s.random_with(ctx.preview, &cuts)? * pool.len() as f64).floor() as usize].clone()
    };
    if selected.is_none() {
        if k.is("3") && s.random_with(ctx.preview, &[0., 1. / 3., 1.])? >= 1.0 / 3.0 {
            k = Kind::Text("3p".into());
        }
        if k.is("17")
            && s.random_with(ctx.preview, &[0., catalog.combat.gold_spell_chance, 1.])?
                >= catalog.combat.gold_spell_chance
        {
            k = Kind::Text("17p".into());
        }
        if k.is("u12") && s.random_with(ctx.preview, &[0., 0.1, 1.])? >= 0.1 {
            k = Kind::Text("u12p".into());
        }
    }
    let group = if k.is("u25") {
        let id = format!("group{}", s.serial);
        s.serial += 1;
        Some(id)
    } else {
        None
    };
    let d = catalog.by_kind(&k);
    let mut cards = vec![];
    for _ in 0..if group.is_some() { 8 } else { 1 } {
        let mut card = Card::new(
            format!("c{}", s.serial),
            k.clone(),
            s.turns[s.active],
            s.ply,
        );
        card.summon_pool = Some(if ultimate { "ultimate" } else { "normal" }.into()).into();
        s.serial += 1;
        if let Some(limit) = d.spell.or(d.weapon).filter(|v| *v >= 0.0) {
            card.expires_at = Some(s.turns[s.active] + limit).into();
        }
        if let Some(group) = &group {
            card.group = Some(group.clone()).into();
        }
        hand_mut(s).push(card.clone());
        cards.push(card);
    }
    ctx.emit(
        s,
        json!({"type":"summon","owner":s.active,"text":d.name,"ultimate":ultimate}),
        Some(format!(
            "{}召唤：{}{}",
            if ultimate { "终极" } else { "普通" },
            d.name,
            if group.is_some() { " ×8" } else { "" }
        )),
    );
    Ok(cards)
}
fn summon(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let (shrine, ultimate) = prepare_summon(s, c)?;
    if !shrine && ultimate {
        pay(s, 2.0, "终极召唤需要2人头。")?;
    }
    summon_prepared(s, c, catalog, ctx, shrine, ultimate)
}
pub fn prepare_summon(s: &State, c: &Command) -> Result<(bool, bool), Failure> {
    ensure(!s.summon_offer.is_some(), "先从候选召唤中选出两个结果。")?;
    ensure(s.summon_slots > 0.0, "本回合召唤次数已用完。")?;
    let shrine = s.mode.as_deref() == Some("shrine");
    if shrine {
        ensure(
            c.ultimate != Some(false) || c.mode.as_deref() != Some("normal"),
            "常驻召唤使用终极池；普通池需消耗2人头额外召唤。",
        )?;
    }
    let ultimate = shrine || c.ultimate == Some(true);
    if !shrine && ultimate {
        ensure(s.heads[s.active] >= 2.0, "终极召唤需要2人头。")?;
    }
    Ok((shrine, ultimate))
}
fn summon_prepared(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
    shrine: bool,
    ultimate: bool,
) -> Result<(), Failure> {
    if shrine && *s.regular_summons == Some(2.0) && s.aura(s.active, "s13") {
        let count = if s.random_with(ctx.preview, &[0., 1. / 3., 1.])? < 1.0 / 3.0 {
            4
        } else {
            3
        };
        let mut groups = vec![];
        for i in 0..count {
            groups.push(draw(
                s,
                true,
                if i == 0 { c.chosen_kind.as_ref() } else { None },
                catalog,
                ctx,
            )?);
        }
        hand_mut(s).retain(|v| !groups.iter().flatten().any(|card| card.id == v.id));
        s.summon_offer = (Some(
            crate::model::SummonOffer {
                owner: s.active,
                groups,
                count: 2,
                extra: Default::default(),
            }
            .into(),
        ))
        .into();
        s.summon_slots -= 2.0;
        s.regular_summons = (Some(0.)).into();
    } else {
        draw(s, ultimate, c.chosen_kind.as_ref(), catalog, ctx)?;
        s.summon_slots -= 1.0;
        if shrine && s.regular_summons.unwrap_or(0.) > 0.0 {
            s.regular_summons = (s.regular_summons.map(|n| n - 1.)).into();
        }
    }
    Ok(())
}
fn choose_summons(s: &mut State, c: &Command, ctx: &mut Resolution) -> Result<(), Failure> {
    let offer = s
        .summon_offer
        .as_ref()
        .filter(|v| v.owner == s.active)
        .ok_or(Failure::Invalid("当前没有待选的召唤结果。"))?;
    let groups = &offer.groups;
    let indices = c.offer_indices.as_deref().unwrap_or(&[]);
    ensure(
        indices.len() == 2
            && indices[0] != indices[1]
            && indices
                .iter()
                .all(|i| i.fract() == 0.0 && *i >= 0.0 && *i < groups.len() as f64),
        "请选择两个不同的完整召唤结果。",
    )?;
    let cards: Vec<_> = indices
        .iter()
        .flat_map(|i| groups[*i as usize].iter().cloned())
        .collect();
    hand_mut(s).extend(cards);
    s.summon_offer = (None).into();
    ctx.emit(
        s,
        json!({"type":"summon","owner":s.active,"text":"老千K · 选定两个结果"}),
        None,
    );
    Ok(())
}
pub fn deploy_card(s: &State, c: &Command, catalog: &Catalog) -> Result<Card, Failure> {
    card(s, c)
        .filter(|v| {
            let d = &catalog[&v.kind.clone().key()];
            d.spell.is_none() && d.weapon.is_none() && !d.aura
        })
        .ok_or(Failure::Invalid("请选择待部署随从。"))
}
/// 对应 TS prepareDeploy；先只读检查部署域，通过后才复制和模拟完整结算。
pub fn prepare_deploy(s: &State, c: &Command, catalog: &Catalog) -> Result<(Card, Point), Failure> {
    let card = deploy_card(s, c, catalog)?;
    let (Some(x), Some(y)) = (c.x, c.y) else {
        return Err(Failure::Invalid("请选择棋盘格。"));
    };
    ensure(x.fract() == 0.0 && y.fract() == 0.0, "请选择棋盘格。")?;
    let at = Point { x, y };
    let k = card.kind.clone().key();
    let ghost = template(s, &k, s.active, at, "preview", catalog);
    ensure(
        can_deploy(s, &ghost, at, catalog),
        "非法部署：检查行权限、占位、基地与独行侠禁区。",
    )?;
    Ok((card, at))
}
fn deploy(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let (card, at) = prepare_deploy(s, c, catalog)?;
    let k = card.kind.clone().key();
    deploy_unit(
        s,
        &k,
        s.active,
        at,
        card.group.as_deref(),
        c.charge == Some(true),
        catalog,
        ctx,
    );
    remove_card(s, &card);
    Ok(())
}
pub fn prepare_charge(
    s: &State,
    c: &Command,
    catalog: &Catalog,
) -> Result<(Kind, crate::model::Charge, f64), Failure> {
    let u = s
        .unit(c.unit_id.as_deref().unwrap_or(""))
        .ok_or(Failure::Invalid("请选择仍在场上的随从。"))?;
    let k = c.ability.as_ref().unwrap_or(&u.kind).clone();
    ensure(u.has(&k.key()), "该棋子没有选定的蓄力能力。")?;
    let u = actor(s, c, catalog)?;
    ensure(
        u.mode == "none" || u.mode == "charge",
        "本回合已选择另一操作模式，剩余攻击不能换成移动或技能。",
    )?;
    if u.mode == "none" {
        ensure(movement_stats(s, u, catalog).1 > 0.0, "本回合操作已用完。")?;
    }
    let d = catalog.by_kind(&k);
    let mode = c.mode.as_deref().unwrap_or("");
    let once = if u.kind.is("u6") {
        u.once_used
    } else {
        u.ability_usage
            .as_ref()
            .and_then(|v| v.get("u6"))
            .is_some_and(|v| v.once)
    };
    let max = if (mode == "move" && d.movement.fract() != 0.0)
        || (mode == "attack" && d.actions == 0.5)
    {
        1.0
    } else if mode == "attack" && k.is("4") && !u.silenced {
        5.0
    } else if mode == "attack" && k.is("15") && !u.silenced {
        catalog.combat.accumulator.max
    } else if mode == "attack" && k.is("u2") && !u.silenced {
        4.0
    } else if mode == "skill" && k.is("21") && !u.silenced {
        2.0
    } else if mode == "skill" && k.is("u6") && !u.silenced && !once {
        1.0
    } else {
        0.0
    };
    ensure(max > 0.0, "这枚随从没有此类蓄力。")?;
    let r = reserve(u, &k, catalog);
    let value = r.charge;
    ensure(value < max, "该类蓄力已满。")?;
    ensure(
        value == 0.0 || r.charge_type.as_str() == mode,
        "当前蓄力属于另一模式。",
    )?;
    Ok((k, r, max))
}
fn charge(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let (k, mut r, max) = prepare_charge(s, c, catalog)?;
    let u = s.unit(c.unit_id.as_deref().unwrap()).unwrap();
    let value = r.charge;
    r.charge_type = crate::model::ChargeMode::parse(c.mode.as_deref().unwrap_or(""));
    r.charge = value + 1.0;
    r.last_charge = s.ply + u.offset;
    ctx.facts = ctx
        .presentation_enabled()
        .then(|| json!({"action":"charge","actor":u.actor_event()}));
    let u = s.unit_mut(c.unit_id.as_deref().unwrap()).unwrap();
    if k == u.kind {
        u.reserve = r;
    } else {
        // 与 withAbilityCharge 一样只回写四个资源字段，原生蓄力保持独立。
        u.ability_charges
            .get_or_insert_with(Default::default)
            .insert(k.key(), r);
    }
    finish(u);
    let event = json!({"type":"skill","to":u.actor_event(),"owner":u.owner,"text":format!("蓄力 {}/{}",value+1.0,max)});
    ctx.emit(s, event, None);
    ctx.facts = None;
    Ok(())
}
/// 全部装备拒绝条件先只读验证；正式替换与预检共享顺序，后续没有随机边界。
pub fn prepare_equip(
    s: &State,
    c: &Command,
    catalog: &Catalog,
) -> Result<(Card, Kind, f64), Failure> {
    let card = card(s, c)
        .filter(|v| catalog[&v.kind.clone().key()].weapon.is_some())
        .ok_or(Failure::Invalid("请选择武器牌。"))?;
    let k = card.kind.clone();
    let u = s
        .unit(c.target_id.as_deref().unwrap_or(""))
        .ok_or(Failure::Invalid("请选择仍在场上的随从。"))?;
    ensure(
        u.side() == s.active && catalog.by_kind(&u.kind).landmark.is_none(),
        "只能给非中立的友方随从装备武器。",
    )?;
    ensure(!u.any(&["10", "s7"]), "投石机与YYF不能装备武器。")?;
    let mage = u.native_and_traits().any(|k| catalog.by_kind(k).mage);
    ensure(!(k.is("u5") || k.is("s16")) || mage, "这件法杖仅限法师。")?;
    ensure(!k.is("u28") || !mage, "炎魔之心仅限非法师。")?;
    ensure(
        !k.is("u28") || !u.charged_on_deploy || extra_number(u, "deployedAt") != s.ply,
        "冲锋随从部署当回合不能装备炎魔之心。",
    )?;
    let without = u.max_hp
        - u.equipment
            .iter()
            .map(|k| catalog.traits.weapon_health(k))
            .sum::<f64>();
    ensure(
        without + catalog.traits.weapon_health(&k) > 0.0,
        "更换这件武器会使生命上限归零，不能装备。",
    )?;
    Ok((card, k, without))
}
fn equip(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let (card, k, without) = prepare_equip(s, c, catalog)?;
    let u = s.unit_mut(c.target_id.as_deref().unwrap()).unwrap();
    crate::traits::install_weapon(u, &k, without, Some(&json!(card.id)), &catalog.traits);
    let event = json!({"type":"shield","to":u.actor_event(),"owner":u.owner,"text":format!("装备 · {}",catalog.by_kind(&k).name),"ultimate":true});
    remove_card(s, &card);
    ctx.facts = ctx
        .presentation_enabled()
        .then(|| json!({"action":"equip","ability":k}));
    ctx.emit(s, event, None);
    ctx.facts = None;
    Ok(())
}
fn aura(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    ensure(
        s.phase == "play" || s.phase == "shrine-setup",
        "请在行动或开局入场阶段启用光环。",
    )?;
    let card = card(s, c)
        .filter(|v| catalog[&v.kind.clone().key()].aura)
        .ok_or(Failure::Invalid("请选择光环牌。"))?;
    let k = card.kind.clone();
    ensure(!s.aura(s.active, &k.key()), "这个永久光环已经启用。")?;
    let entry = crate::model::Aura {
        kind: k.clone(),
        parity: card.parity.clone(),
        used_ply: Default::default(),
        extra: Default::default(),
    };
    ensure(
        !k.is("s9") || entry.parity.is_some(),
        "玉碎的开局奇偶选择缺失。",
    )?;
    s.auras_mut(s.active).push(entry);
    remove_card(s, &card);
    ctx.emit(s,json!({"type":"skill","owner":s.active,"text":format!("永久光环 · {}",catalog.by_kind(&k).name)}),None);
    Ok(())
}
/// 对应 TS summonPool：新牌优先保存的来源池，旧牌按图鉴与派生种类回退。
pub fn summon_pool<'a>(card: &'a Card, catalog: &Catalog) -> Option<&'a str> {
    card.summon_pool.as_deref().or_else(|| {
        let k = card.kind.clone();
        if catalog.pools["normal"].contains(&k) || k.is("3p") || k.is("17p") {
            Some("normal")
        } else if catalog.pools["ultimate"].contains(&k) || k.is("u12p") {
            Some("ultimate")
        } else {
            None
        }
    })
}
/// 对应 TS rerollCommands；候选与正式资格共用可用来源，不用错误文本过滤。
pub fn reroll_commands(s: &State, card: &Card, catalog: &Catalog) -> Vec<Command> {
    let group = card.group.as_deref();
    if ["synthesis", "shrine-draft", "shrine-setup"].contains(&s.phase.as_str())
        || s.summon_offer.is_some()
        || s.winner.is_some_and(crate::model::Winner::terminal)
        || !s.pending.is_empty()
        || s.summon_slots != 0.0
        || card.summoned_ply != Some(s.ply)
        || !hand(s).iter().any(|v| v.id == card.id)
        || summon_pool(card, catalog).is_none()
        || (group.is_some() && hand(s).iter().filter(|v| v.group == card.group).count() != 8)
    {
        return vec![];
    }
    let card_id: Rc<str> = Rc::from(card.id.as_str());
    let base = || Command {
        card_id: Some(Rc::clone(&card_id)),
        ..Command::new("reroll")
    };
    let mut commands = vec![];
    if card.kind.is("u13") && s.turns[s.active] <= 5.0 && card.rerolled != Some(true) {
        commands.push(base());
    }
    let mut mages: Vec<_> = s
        .units
        .iter()
        .filter(|u| {
            u.has("u13")
                && u.owner == s.active
                && !u.silenced
                && u.extra
                    .get("rerollUsedPly")
                    .map(|v| number(v) != s.ply)
                    .unwrap_or(extra_number(u, "freeUsed") != s.ply + u.offset)
        })
        .collect();
    mages.sort_by(|a, b| extra_number(a, "deployedAt").total_cmp(&extra_number(b, "deployedAt")));
    for mage in mages {
        commands.push(Command {
            unit_id: Some(Rc::from(mage.id.as_str())),
            ..base()
        });
    }
    commands
}
/// 改判移除手牌、占用来源与抽牌之前的完整只读准备。
pub fn prepare_reroll(s: &State, c: &Command, catalog: &Catalog) -> Result<(Card, bool), Failure> {
    let card = card(s, c)
        .filter(|v| v.summoned_ply == Some(s.ply))
        .ok_or(Failure::Invalid("改判仅限本回合刚召唤的牌。"))?;
    let group = card.group.as_deref();
    if group.is_some() {
        ensure(
            hand(s).iter().filter(|v| v.group == card.group).count() == 8,
            "已有克隆部署，不可对半批军团改判。",
        )?;
    }
    ensure(
        s.summon_slots == 0.0,
        "请先用完本回合的召唤次数，再选择改判。",
    )?;
    ensure(
        reroll_commands(s, &card, catalog)
            .iter()
            .any(|option| option.unit_id == c.unit_id),
        "需要一名本回合尚未改判的友方改判小法师，或前五回合刚抽到的自身。",
    )?;
    let ultimate = summon_pool(&card, catalog) == Some("ultimate");
    Ok((card, ultimate))
}
fn reroll(
    s: &mut State,
    c: &Command,
    catalog: &Catalog,
    ctx: &mut Resolution,
) -> Result<(), Failure> {
    let (card, ultimate) = prepare_reroll(s, c, catalog)?;
    let group = card.group.as_deref();
    let k = card.kind.clone();
    if let Some(id) = &c.unit_id {
        let ply = s.ply;
        s.unit_mut(id)
            .unwrap()
            .extra
            .insert("rerollUsedPly".into(), json!(ply));
    }
    hand_mut(s).retain(|v| {
        if group.is_some() {
            v.group != card.group
        } else {
            v.id != card.id
        }
    });
    let cards = draw(s, ultimate, c.chosen_kind.as_ref(), catalog, ctx)?;
    for v in hand_mut(s) {
        if cards.iter().any(|c| c.id == v.id) {
            v.rerolled = Some(true).into();
        }
    }
    ctx.emit(
        s,
        json!({"type":"skill","owner":s.active,"text":"改判"}),
        Some(format!("{}重新召唤", catalog.by_kind(&k).name)),
    );
    Ok(())
}
pub fn prepare_phase(s: &State, command: &str) -> Result<(), Failure> {
    match command {
        "begin" => ensure(
            s.phase == "summon" && s.summon_slots == 0.0,
            "请先完成所有召唤。",
        ),
        "skip-synthesis" => ensure(s.phase == "synthesis", "当前不是合成窗口。"),
        "finish-shrine-setup" => ensure(s.phase == "shrine-setup", "当前不是神龛入场阶段。"),
        _ => Ok(()),
    }
}
pub fn prepare_extra(s: &State, c: &Command) -> Result<(bool, f64, &'static str), Failure> {
    ensure(
        s.mode.as_deref() == Some("shrine") && s.phase == "summon" && !s.summon_offer.is_some(),
        "人头额外召唤仅限神龛模式回合开始。",
    )?;
    let ultimate = c.ultimate != Some(false);
    let cost = if ultimate { 3.0 } else { 2.0 };
    let message = if ultimate {
        "本次终极召唤需要3人头。"
    } else {
        "本次普通召唤需要2人头。"
    };
    ensure(s.heads[s.active] >= cost, message)?;
    Ok((ultimate, cost, message))
}
pub fn apply(
    previous: &State,
    c: &Command,
    catalog: &Catalog,
    preview: bool,
) -> Result<State, Failure> {
    let mut s = previous.fork_command();
    normalize_guards(&mut s);
    let mut ctx = Resolution {
        preview,
        ..Default::default()
    };
    match c.kind.as_str() {
        "skill" => crate::abilities::skill(&mut s, c, catalog, &mut ctx)?,
        "cast" => crate::spells::cast(&mut s, c, catalog, &mut ctx)?,
        "clock" => crate::shrines::clock(&mut s, c, catalog, &mut ctx)?,
        "shatter" => crate::shrines::shatter(&mut s, c, catalog, &mut ctx)?,
        "end" => crate::lifecycle::end(&mut s, catalog, &mut ctx)?,
        "synthesize" => crate::synthesis::synthesize(&mut s, c, catalog, &mut ctx)?,
        "craft" => {
            let mut command = c.clone();
            command.recipe_id = Some("firelord".into());
            command.material_ids = c.card_ids.clone();
            crate::synthesis::synthesize(&mut s, &command, catalog, &mut ctx)?;
        }
        "choose-shrine" => crate::shrines::choose(&mut s, c, catalog, &mut ctx)?,
        "finish-shrine-setup" => {
            prepare_phase(&s, &c.kind)?;
            s.shrine_setup_done
                .get_or_insert_with(Vec::new)
                .push(s.active);
            if s.active == 1 {
                s.active = 2;
            } else {
                s.active = 1;
                s.ply = 1.0;
                crate::lifecycle::begin(&mut s, catalog, &mut ctx)?;
            }
        }
        "summon" => summon(&mut s, c, catalog, &mut ctx)?,
        "choose-summons" => choose_summons(&mut s, c, &mut ctx)?,
        "extra-summon" => {
            let (ultimate, cost, message) = prepare_extra(&s, c)?;
            pay(&mut s, cost, message)?;
            draw(&mut s, ultimate, c.chosen_kind.as_ref(), catalog, &mut ctx)?;
        }
        "deploy" => deploy(&mut s, c, catalog, &mut ctx)?,
        "charge" => charge(&mut s, c, catalog, &mut ctx)?,
        "equip" => equip(&mut s, c, catalog, &mut ctx)?,
        "activate-aura" => aura(&mut s, c, catalog, &mut ctx)?,
        "reroll" => reroll(&mut s, c, catalog, &mut ctx)?,
        "begin" => {
            prepare_phase(&s, &c.kind)?;
            s.phase = "play".into();
            ctx.emit(
                &mut s,
                json!({"type":"turn","owner":previous.active,"text":"行动阶段"}),
                None,
            );
        }
        "skip-synthesis" => {
            prepare_phase(&s, &c.kind)?;
            s.phase = "summon".into();
            ctx.emit(
                &mut s,
                json!({"type":"turn","owner":previous.active,"text":"进入召唤阶段"}),
                None,
            );
        }
        _ => return Err(Failure::Unsupported("command-kind")),
    }
    // 对应 TS transition：预检只消费合法性，丢弃局面前无需同步派生状态。
    if !preview {
        sync(&mut s, catalog);
        terminal(&mut s, &mut ctx);
    }
    Ok(s)
}

#[cfg(test)]
mod reroll_tests {
    use super::*;

    #[test]
    fn reroll_sources_and_previews_preserve_order_errors_randomness_and_input() {
        let catalog = crate::catalog::embedded().unwrap();
        let mut s = crate::runtime::create(73127, false, &catalog).unwrap();
        s.phase = "play".into();
        s.summon_slots = 0.0;
        s.ply = 5.0;
        s.turns[1] = 3.0;
        s.hands[1] = serde_json::from_value(json!([
            {"id":"fresh","kind":"u13","drawnAt":3,"summonedPly":5,"summonPool":"ultimate"},
            {"id":"old","kind":1,"drawnAt":2,"summonedPly":3,"summonPool":"normal"}
        ]))
        .unwrap();
        for (i, (id, deployed, silenced, used)) in [
            ("late", 3.0, false, false),
            ("early", 1.0, false, false),
            ("tied", 1.0, false, false),
            ("silenced", 0.0, true, false),
            ("spent", 0.0, false, true),
        ]
        .into_iter()
        .enumerate()
        {
            let mut u = template(
                &s,
                "u13",
                1,
                Point {
                    x: 1.0 + i as f64,
                    y: 4.0,
                },
                id,
                &catalog,
            );
            u.deployed_at = deployed;
            u.silenced = silenced;
            if used {
                u.extra.insert("rerollUsedPly".into(), json!(s.ply));
            }
            s.units.push(u);
        }
        let before = serde_json::to_value(&s).unwrap();
        let commands = reroll_commands(&s, &hand(&s)[0], &catalog);
        assert_eq!(
            commands
                .iter()
                .map(|c| c.unit_id.as_deref())
                .collect::<Vec<_>>(),
            vec![None, Some("early"), Some("tied"), Some("late")]
        );
        assert!(reroll_commands(&s, &hand(&s)[1], &catalog).is_empty());
        for phase in ["play", "summon"] {
            s.phase = phase.into();
            for card in ["fresh", "old", "missing"] {
                for source in [
                    None,
                    Some("early"),
                    Some("silenced"),
                    Some("spent"),
                    Some("missing"),
                ] {
                    for chosen in [None, Some("u1")] {
                        let c: Command = serde_json::from_value(json!({
                            "type":"reroll","cardId":card,"unitId":source,"chosenKind":chosen
                        }))
                        .unwrap();
                        let actual =
                            crate::inspection::Queries::default().inspect(&s, &c, &catalog);
                        let expected = crate::command::execute(&s, &c, &catalog, true).map(|_| ());
                        assert_eq!(
                            format!("{actual:?}"),
                            format!("{expected:?}"),
                            "{phase}:{card}:{source:?}:{chosen:?}"
                        );
                    }
                }
            }
        }
        s.phase = "play".into();
        assert_eq!(serde_json::to_value(&s).unwrap(), before);
    }
}
