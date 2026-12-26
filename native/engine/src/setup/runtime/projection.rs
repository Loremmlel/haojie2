//! v2 存档保留扩展。公开位置只读取规则字段，只有需裁剪的数据才写时分离。
use crate::model::{Kind, State, Unit};
use serde_json::Value;
use std::rc::Rc;

// 类型化记录的扩展不参与规则。只读列表仍与权威快照共享。
macro_rules! strip_extensions {
    ($list:expr) => {{
        let list = $list;
        if list.iter().any(|item| !item.extra.is_empty()) {
            for item in list.iter_mut() {
                item.extra.clear();
            }
        }
    }};
}

fn unit_field(key: &str, value: &Value, landmark: bool) -> bool {
    match key {
        "bannerHp" | "extraOperations" | "expiresAt" | "hookReadyAt" | "hookExpiresAt"
        | "rerollUsedPly" => value.is_number(),
        "dormantSince" | "rebuildTicks" => landmark && value.is_number(),
        "bladeQualified" | "overMaxFromBanner" => value.is_boolean(),
        "group" => value.is_string(),
        "guardSourceIds" => value
            .as_array()
            .is_some_and(|v| v.iter().all(Value::is_string)),
        "equipmentIds" => value.is_object(),
        _ => false,
    }
}

fn unit(u: &mut Unit, landmark: bool) {
    if u.extra.iter().any(|(k, v)| !unit_field(k, v, landmark)) {
        u.extra.retain(|k, v| unit_field(k, v, landmark));
    }
    let valid_id = |key: &str, value: &Value| Kind::known_key(key) && value.is_string();
    if u.extra
        .get("equipmentIds")
        .and_then(Value::as_object)
        .is_some_and(|ids| ids.iter().any(|(k, v)| !valid_id(k, v)))
        && let Some(ids) = u
            .extra
            .get_mut("equipmentIds")
            .and_then(Value::as_object_mut)
    {
        ids.retain(|k, v| valid_id(k, v));
    }
    if u.ability_usage
        .as_ref()
        .is_some_and(|map| map.keys().any(|k| !Kind::known_key(k)))
    {
        u.ability_usage
            .as_mut()
            .unwrap()
            .retain(|k, _| Kind::known_key(k));
    }
    if u.ability_charges
        .as_ref()
        .is_some_and(|map| map.keys().any(|k| !Kind::known_key(k)))
    {
        u.ability_charges
            .as_mut()
            .unwrap()
            .retain(|k, _| Kind::known_key(k));
    }
    if u.received_damage
        .as_ref()
        .is_some_and(|records| records.iter().any(|r| !r.extra.is_empty()))
    {
        for record in u.received_damage.as_mut().unwrap().iter_mut() {
            record.extra.clear();
        }
    }
}

fn death_field(key: &str, value: &Value) -> bool {
    match key {
        "id" | "group" => value.is_string(),
        "kind" => value.is_number() || value.is_string(),
        "owner" | "ply" => value.is_number(),
        "revived" => value.is_boolean(),
        _ => false,
    }
}

pub(super) fn restrict(s: &mut State) -> Result<(), String> {
    s.turns.extra.clear();
    s.bases.extra.clear();
    s.base_effects.extra.clear();
    s.heads.extra.clear();
    s.bonus.extra.clear();
    s.hands.extra.clear();
    for hand in s.hands.values_mut() {
        strip_extensions!(hand);
    }
    if let Some(auras) = s.auras.as_mut() {
        auras.extra.clear();
        for side in auras.values_mut() {
            strip_extensions!(side);
        }
    }
    strip_extensions!(&mut s.hazards);
    strip_extensions!(&mut s.siphons);
    strip_extensions!(&mut s.ice_marks);
    if let Some(offer) = s.summon_offer.as_mut()
        && (!offer.extra.is_empty() || offer.groups.iter().flatten().any(|c| !c.extra.is_empty()))
    {
        let offer = Rc::make_mut(offer);
        offer.extra.clear();
        for card in offer.groups.iter_mut().flatten() {
            card.extra.clear();
        }
    }
    for u in &mut s.units {
        unit(u, false);
    }
    for u in s.landmarks.iter_mut().flatten() {
        unit(u, true);
    }
    for r in &mut s.pending {
        unit(&mut r.source, false);
    }
    if let Some(frames) = &mut s.clock_frames {
        frames.retain(|side, _| matches!(side.as_str(), "1" | "2"));
        for pair in frames.values_mut() {
            for item in [&mut pair.current, &mut pair.previous]
                .into_iter()
                .flatten()
            {
                let frame = Rc::make_mut(item);
                frame.turns.extra.clear();
                for u in &mut frame.units {
                    unit(u, false);
                }
            }
        }
    }
    for i in 0..s.deaths.len() {
        let fields = s.deaths[i].as_object().ok_or("阵亡记录必须为对象")?;
        if fields.iter().any(|(k, v)| !death_field(k, v)) {
            let record = Rc::make_mut(&mut Rc::make_mut(&mut s.deaths)[i]);
            record
                .as_object_mut()
                .unwrap()
                .retain(|k, v| death_field(k, v));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{observe, place_unit, play_state, public_view};
    use serde_json::json;

    #[test]
    fn one_secret_choice_cannot_be_revealed_by_an_imported_flag() {
        let catalog = crate::catalog::embedded().unwrap();
        let mut wire = json!(crate::runtime::create(30, true, &catalog).unwrap());
        let d = &mut wire["shrineDraft"];
        d["committed"]["2"] = json!(true);
        d["choices"]["2"] = json!({"kind":"s9","parity":"even"});
        let loaded: State = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(
            observe(&loaded, 1).unwrap()["shrineDraft"]["choices"],
            json!({})
        );
        assert_eq!(
            observe(&loaded, 2).unwrap()["shrineDraft"]["choices"]["2"]["parity"],
            "even"
        );
        wire["shrineDraft"]["revealed"] = json!(true);
        let invalid: State = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(observe(&invalid, 1).unwrap_err(), "神龛揭示状态无效。");
        wire["shrineDraft"]["committed"]["1"] = json!(true);
        let missing: State = serde_json::from_value(wire).unwrap();
        assert!(observe(&missing, 1).is_err());
    }

    #[test]
    fn typed_records_and_all_nested_unit_copies_have_the_same_boundary() {
        let (catalog, mut state) = play_state(41);
        place_unit(&mut state, "u21", 1, 3., 6., "actor", &catalog);
        let mut wire = json!(state);
        let u = &mut wire["units"][0];
        u["private"] = json!("private");
        u["bannerHp"] = json!(10);
        u["guardSourceIds"] = json!(["a", "b"]);
        u["equipmentIds"] = json!({"u28":"weapon","private":"hidden"});
        u["receivedDamage"] = json!([{"ply":4,"amount":10,"private":1}]);
        u["abilityUsage"] = json!({"21":{"once":false,"free":-1},"private":{"once":true,"free":4}});
        let source = u.clone();
        wire["pending"] = json!([{"kind":"death-shot","source":source,"amount":10,"owner":1}]);
        wire["clockFrames"] = json!({"1":{"current":{"turns":{"1":2,"2":2,"private":1},"ply":4,"units":[source]}},"private":{}});
        wire["turns"]["private"] = json!(1);
        wire["hands"]["private"] = json!("private");
        wire["summonOffer"] =
            json!({"owner":1,"count":1,"groups":[[{"kind":1,"id":"c","private":2}]],"private":1});
        wire["auras"] = json!({"1":[{"kind":"s2","private":1}],"2":[],"private":1});
        wire["hazards"] = json!([{"id":"h","owner":1,"axis":"row","line":3,"due":8,"private":1}]);
        wire["iceMarks"] =
            json!([{"id":"i","sourceId":"x","owner":1,"x":2,"y":4,"due":8,"private":1}]);
        wire["siphons"] =
            json!([{"id":"s","sourceId":"x","owner":1,"fromId":"a","toId":"b","private":1}]);
        let loaded: State = serde_json::from_value(wire).unwrap();
        let saved = json!(loaded);
        let public = observe(&loaded, 1).unwrap();
        assert!(saved.to_string().contains("private"));
        assert!(!public.to_string().contains("private"));
        assert_eq!(public["units"][0], public["pending"][0]["source"]);
        assert_eq!(
            public["units"][0],
            public["clockFrames"]["1"]["current"]["units"][0]
        );
        assert_eq!(public["units"][0]["equipmentIds"], json!({"u28":"weapon"}));
        assert_eq!(public["units"][0]["guardSourceIds"], json!(["a", "b"]));
        assert_eq!(public["units"][0]["bannerHp"], 10);
        assert_eq!(public["units"][0]["receivedDamage"][0]["amount"], 10.);
        assert!(public["units"][0]["abilityUsage"].get("21").is_some());
        assert_eq!(json!(loaded), saved);
        let clean = crate::options::position(&public).unwrap();
        assert_eq!(observe(&clean, 1).unwrap(), public);
        assert_eq!(
            crate::ai::keys::fingerprint(&clean),
            crate::canonical::key(&public)
        );
        let view = public_view(&clean, 1).unwrap();
        assert!(Rc::ptr_eq(&view.position().deaths, &clean.deaths));
        for key in catalog.entries.keys() {
            assert!(Kind::known_key(key), "{key}");
        }
    }
}
