//! 共用规则包边界：完整校验后返回不可变目录。
mod combat;
use crate::model::{self, Catalog, Definition, PROTOCOL, RULESET};
pub use combat::CombatRules;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const RULES: &[u8] = include_bytes!("../../data/rules.json");

pub fn rules_hash() -> String {
    format!("{:x}", Sha256::digest(RULES))
}

/// 使用随二进制交付的规则；先核对原始字节哈希，再执行与开发初始化相同的校验。
pub fn embedded() -> Result<Catalog, String> {
    let manifest: Value = serde_json::from_slice(include_bytes!("../../data/manifest.json"))
        .map_err(|e| e.to_string())?;
    if manifest["sha256"] != rules_hash() {
        return Err("embedded rules package hash mismatch".into());
    }
    from_request(serde_json::from_slice(RULES).map_err(|e| e.to_string())?)
}

/// 消费一份初始化请求；不修改驻留状态，任何字段失败都丢弃本次构建结果。
pub fn from_request(mut request: Value) -> Result<Catalog, String> {
    if request["protocol"] != PROTOCOL || request["ruleset"] != RULESET {
        return Err("protocol/ruleset mismatch".into());
    }
    let definitions: Vec<Definition> =
        serde_json::from_value(request["catalog"].take()).map_err(|e| e.to_string())?;
    let mut entries = BTreeMap::new();
    for d in definitions {
        if entries.insert(d.id.key(), std::rc::Rc::new(d)).is_some() {
            return Err("duplicate catalog kind".into());
        }
    }
    if entries.is_empty() {
        return Err("empty catalog".into());
    }
    let combat = serde_json::from_value(request["combat"].take())
        .map_err(|e| format!("invalid combat rules: {e}"))?;
    let traits = serde_json::from_value(request["traits"].take())
        .map_err(|e| format!("invalid trait rules: {e}"))?;
    let pools: BTreeMap<String, Vec<model::Kind>> =
        serde_json::from_value(request["summonPools"].take()).map_err(|e| e.to_string())?;
    for name in ["normal", "ultimate", "shrine"] {
        if !pools.get(name).is_some_and(|pool| {
            !pool.is_empty() && pool.iter().all(|k| entries.contains_key(&k.key()))
        }) {
            return Err(format!("invalid summon pool: {name}"));
        }
    }
    if pools["shrine"].len() < 3 {
        return Err("shrine pool requires at least 3 entries".into());
    }
    let recipes: Vec<Value> =
        serde_json::from_value(request["recipes"].take()).map_err(|e| e.to_string())?;
    if recipes.is_empty()
        || recipes.iter().any(|r| {
            r["id"].as_str().is_none_or(str::is_empty)
                || !r["source"]
                    .as_str()
                    .is_some_and(|s| ["board", "hand"].contains(&s))
                || ["material", "result"].iter().any(|k| {
                    serde_json::from_value::<model::Kind>(r[k].clone())
                        .map_or(true, |k| !entries.contains_key(&k.key()))
                })
        })
    {
        return Err("invalid synthesis recipes".into());
    }
    Ok(Catalog {
        numbers: std::array::from_fn(|i| entries.get(&i.to_string()).cloned()),
        named: std::array::from_fn(|i| entries.get(model::CatalogKind::NAMES[i]).cloned()),
        entries,
        combat,
        traits,
        pools,
        recipes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn catalog_indices_match_the_loaded_rules_and_keep_extensions() {
        let mut request: Value = serde_json::from_slice(RULES).unwrap();
        let mut extra = request["catalog"][0].clone();
        extra["id"] = json!("custom-kind");
        request["catalog"].as_array_mut().unwrap().push(extra);
        let catalog = from_request(request).unwrap();
        for (key, entry) in &catalog.entries {
            assert_eq!(entry.id.key_ref(), key.as_str());
            assert!(std::ptr::eq(catalog.by_kind(&entry.id), entry.as_ref()));
        }
        let unknown = model::Kind::Text("missing-kind".into());
        assert!(catalog.get_kind(&unknown).is_none());
    }

    #[test]
    fn combat_rules_preserve_loaded_numbers_and_reject_missing_fields() {
        let mut request: Value = serde_json::from_slice(RULES).unwrap();
        request["combat"]["sageAuraAttack"] = json!(-0.0);
        request["combat"]["charger"]["heavyChance"] = json!(0.125);
        let c = from_request(request.clone()).unwrap();
        assert_eq!(c.combat.sage_aura_attack.to_bits(), (-0.0f64).to_bits());
        assert_eq!(c.combat.charger.heavy_chance, 0.125);
        request["combat"]["accumulator"]
            .as_object_mut()
            .unwrap()
            .remove("attack");
        assert!(from_request(request).err().unwrap().contains("attack"));
    }
}
