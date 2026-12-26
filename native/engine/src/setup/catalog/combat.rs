//! 图鉴规则包的战斗数值结构，与 TS 的 COMBAT_RULES 同名映射。
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Firelord {
    pub radius: f64,
    pub damage: f64,
    pub splash: f64,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Charger {
    pub heavy_chance: f64,
    pub critical_chance: f64,
    pub heavy_bonus: f64,
    pub bonus: f64,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SuperCritical {
    pub lethal_chance: f64,
    pub double_chance: f64,
    pub lethal_damage: f64,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Vampire {
    pub base: f64,
    pub per_kill: f64,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Accumulator {
    pub attack: f64,
    pub range: f64,
    pub max: f64,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CombatRules {
    pub sacrifice_max_hp_cost: f64,
    pub ward_max_hp_cost: f64,
    pub siphon_limit: usize,
    pub siphon_amount: f64,
    pub revival_window: f64,
    pub sage_aura_attack: f64,
    pub slayer_reflect_rate: f64,
    pub archmage_counter_chance: f64,
    pub archmage_counter_health: f64,
    pub firelord: Firelord,
    pub charger: Charger,
    pub super_critical: SuperCritical,
    pub vampire: Vampire,
    pub miner_base_damage: f64,
    pub front_damage_cap: f64,
    pub king_attack_immunity: f64,
    pub catapult_mark_damage: f64,
    pub accumulator: Accumulator,
    pub giant_area_damage: f64,
    pub gold_spell_chance: f64,
    pub little_gold_immunity: f64,
}
