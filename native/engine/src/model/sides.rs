//! 双方数据在内存按席位直接访问，读写 v2 时使用原对象键。
use serde::{Deserialize, Serialize};
use std::ops::{Index, IndexMut};
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sides<T> {
    #[serde(rename = "1")]
    pub one: T,
    #[serde(rename = "2")]
    pub two: T,
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}
impl<T> Index<usize> for Sides<T> {
    type Output = T;
    fn index(&self, side: usize) -> &T {
        match side {
            1 => &self.one,
            2 => &self.two,
            _ => panic!("无效席位 {side}"),
        }
    }
}
impl<T> IndexMut<usize> for Sides<T> {
    fn index_mut(&mut self, side: usize) -> &mut T {
        match side {
            1 => &mut self.one,
            2 => &mut self.two,
            _ => panic!("无效席位 {side}"),
        }
    }
}
impl<T> Sides<T> {
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        [&mut self.one, &mut self.two].into_iter()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum Winner {
    Side(usize),
    Draw(Draw),
    Legacy(bool),
    Null(()),
}
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Draw {
    #[serde(rename = "draw")]
    Draw,
}
impl Winner {
    pub fn terminal(self) -> bool {
        !matches!(self, Self::Null(_) | Self::Legacy(false) | Self::Side(0))
    }
}
pub fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

/// v2 的可选字段可以缺失，也可以显式写 null；规则只读有效载荷。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Optional<T> {
    #[default]
    Missing,
    Present(Option<T>),
}
impl<T> Optional<T> {
    pub fn missing(&self) -> bool {
        matches!(self, Self::Missing)
    }
    pub fn as_mut(&mut self) -> Option<&mut T> {
        match self {
            Self::Present(v) => v.as_mut(),
            Self::Missing => None,
        }
    }
    pub fn get_or_insert_with(&mut self, make: impl FnOnce() -> T) -> &mut T {
        if self.is_none() {
            *self = Self::Present(Some(make()));
        }
        self.as_mut().unwrap()
    }
}
impl<T> std::ops::Deref for Optional<T> {
    type Target = Option<T>;
    fn deref(&self) -> &Option<T> {
        match self {
            Self::Missing => &None,
            Self::Present(v) => v,
        }
    }
}
impl<T: PartialEq> PartialEq<Option<T>> for Optional<T> {
    fn eq(&self, v: &Option<T>) -> bool {
        self.as_ref() == v.as_ref()
    }
}
impl<T> From<Option<T>> for Optional<T> {
    fn from(v: Option<T>) -> Self {
        if v.is_some() {
            Self::Present(v)
        } else {
            Self::Missing
        }
    }
}
impl<T: Serialize> Serialize for Optional<T> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (**self).serialize(s)
    }
}
impl<'de, T: Deserialize<'de>> Deserialize<'de> for Optional<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Option::deserialize(d).map(Self::Present)
    }
}
