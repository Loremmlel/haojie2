//! 规则记录的类型化字段。未识别的扩展随 v2 快照往返。
use super::{Kind, Optional};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    ops::{Deref, DerefMut},
    rc::Rc,
};
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(transparent)]
pub struct List<T>(Rc<Vec<T>>);
impl<T> FromIterator<T> for List<T> {
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        Self(Rc::new(Vec::from_iter(it)))
    }
}
impl<T> Default for List<T> {
    fn default() -> Self {
        Self(Rc::default())
    }
}
impl<T> Deref for List<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}
impl<T: Clone> DerefMut for List<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        Rc::make_mut(&mut self.0)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Card {
    pub id: String,
    pub kind: Kind,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub drawn_at: Optional<f64>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub summoned_ply: Optional<f64>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub expires_at: Optional<f64>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub group: Optional<String>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub rerolled: Optional<bool>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub summon_pool: Optional<String>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub parity: Optional<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Aura {
    pub kind: Kind,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub used_ply: Optional<f64>,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub parity: Optional<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Hazard {
    pub id: String,
    pub owner: usize,
    pub axis: String,
    pub line: f64,
    pub due: f64,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub source_id: Optional<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IceMark {
    pub id: String,
    pub source_id: String,
    pub owner: usize,
    pub x: f64,
    pub y: f64,
    pub due: f64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Siphon {
    pub id: String,
    pub source_id: String,
    pub owner: usize,
    pub from_id: String,
    pub to_id: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}
impl Card {
    pub fn new(id: String, kind: Kind, drawn_at: f64, ply: f64) -> Self {
        Self {
            id,
            kind,
            drawn_at: Some(drawn_at).into(),
            summoned_ply: Some(ply).into(),
            expires_at: Optional::Missing,
            group: Optional::Missing,
            rerolled: Optional::Missing,
            summon_pool: Optional::Missing,
            parity: Optional::Missing,
            extra: Map::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DamageRecord {
    pub ply: f64,
    pub amount: f64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SummonOffer {
    pub owner: usize,
    pub groups: Vec<Vec<Card>>,
    pub count: usize,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct ShrineChoice {
    pub kind: Kind,
    #[serde(default, skip_serializing_if = "Optional::missing")]
    pub parity: Optional<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct ShrineDraft {
    pub offers: super::Sides<Vec<Kind>>,
    pub committed: super::Sides<bool>,
    pub choices: std::collections::BTreeMap<String, ShrineChoice>,
    pub revealed: bool,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}
impl ShrineDraft {
    pub fn visible(&self, side: usize) -> Option<Self> {
        // 不能单凭外部局面的揭示标记公开另一方的暗选。
        if self.revealed
            && !(self.committed[1]
                && self.committed[2]
                && self.choices.contains_key("1")
                && self.choices.contains_key("2"))
        {
            return None;
        }
        let mut choices = std::collections::BTreeMap::new();
        for p in 1..=2 {
            let k = p.to_string();
            if (self.revealed || p == side)
                && let Some(c) = self.choices.get(&k)
            {
                choices.insert(
                    k,
                    ShrineChoice {
                        kind: c.kind.clone(),
                        parity: c.parity.clone(),
                        extra: Default::default(),
                    },
                );
            }
        }
        let mut offers = self.offers.clone();
        offers.extra.clear();
        let mut committed = self.committed.clone();
        committed.extra.clear();
        Some(Self {
            offers,
            committed,
            choices,
            revealed: self.revealed,
            extra: Default::default(),
        })
    }
}
