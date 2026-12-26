//! 普通装备、神龛强夺和攻击增益共用的能力查询与结算。
use crate::model::{Effect, Kind, Unit};
use serde_json::{Value, json};

impl Unit {
    pub(crate) fn refuses_friendly_attack_buff(&self) -> bool {
        self.any(&["10", "s7"])
    }

    /// 保留鼓舞记录，按当前特性计算实际加成；强夺获得禁手后仍可受到减攻。
    pub(crate) fn attack_effect_amount(&self, effect: &Effect) -> f64 {
        let amount = effect.amount.unwrap_or(0.);
        if amount > 0. && effect.owner == self.owner && self.refuses_friendly_attack_buff() {
            0.
        } else {
            amount
        }
    }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraitRules {
    pub signed_attack: Vec<Kind>,
    pub friendly_source: Vec<Kind>,
    pub friendly_target: Vec<Kind>,
    pub hook_immune: Vec<Kind>,
    weapon_health: std::collections::BTreeMap<String, f64>,
}
impl TraitRules {
    pub fn has(&self, u: &Unit, kinds: &[Kind]) -> bool {
        u.native_and_traits().any(|k| kinds.contains(k))
    }
    pub fn signed(&self, u: &Unit) -> bool {
        self.has(u, &self.signed_attack)
    }
    pub fn hook_immune(&self, u: &Unit) -> bool {
        self.has(u, &self.hook_immune)
    }
    pub fn weapon_health(&self, k: &Kind) -> f64 {
        self.weapon_health
            .get(k.key_ref().as_ref())
            .copied()
            .unwrap_or(0.)
    }
    pub fn friendly(&self, u: &Unit, v: &Unit, c: &crate::model::Catalog) -> bool {
        c.by_kind(&u.kind).attack < 0.
            || self.signed(u)
            || (!u.silenced && self.has(u, &self.friendly_source))
            || (!v.silenced && self.has(v, &self.friendly_target))
    }
}
pub fn install_weapon(
    u: &mut Unit,
    k: &Kind,
    without: f64,
    equipment_id: Option<&Value>,
    rules: &TraitRules,
) {
    u.max_hp = without;
    u.hp = u.hp.min(without);
    u.equipment = vec![k.clone()];
    u.extra.insert(
        "equipmentIds".into(),
        equipment_id.map_or_else(|| json!({}), |id| json!({k.key():id})),
    );
    u.extra.insert("bladeQualified".into(), json!(false));
    u.max_hp += rules.weapon_health(k);
    if k.is("u28") || k.is("s2") {
        u.hp += rules.weapon_health(k);
    }
    u.hp = u.hp.min(u.max_hp);
    if k.is("u28") {
        u.effects.retain(|e| e.kind != "freeze");
    }
    u.extra.remove("overMaxFromBanner");
}
