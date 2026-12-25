//! 常用文本在规则包边界解码一次；旧存档的扩展编号仍保留原文。
use serde::{Deserialize, Serialize};
use std::{
    hash::{Hash, Hasher},
    ops::Deref,
    rc::Rc,
};
macro_rules! symbols {
    ($name:ident { $($variant:ident => $wire:literal),+ $(,)? }) => {
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum $name {
            $(#[serde(rename = $wire)] $variant),+
        }
        impl $name {
            pub const NAMES: &'static [&'static str] = &[$($wire),+];

            pub fn as_str(self) -> &'static str {
                Self::NAMES[self as usize]
            }
            pub fn parse(name: &str) -> Option<Self> {
                match name { $($wire => Some(Self::$variant),)+ _ => None }
            }
        }
        impl Deref for $name {
            type Target = str;
            fn deref(&self) -> &str { self.as_str() }
        }
        impl PartialEq<&str> for $name {
            fn eq(&self, other: &&str) -> bool { self.as_str() == *other }
        }
        impl From<&str> for $name {
            fn from(name: &str) -> Self { Self::parse(name).expect("规则使用已登记类别") }
        }
        impl crate::canonical::Canonical for $name {
            fn write(&self, out: &mut dyn crate::canonical::Sink) { self.as_str().write(out); }
        }
    };
}

symbols!(Phase {
    Draft => "shrine-draft", Setup => "shrine-setup", Synthesis => "synthesis", Summon => "summon",
    Play => "play",
});
symbols!(UnitMode {
    None => "none", Move => "move", Attack => "attack", Skill => "skill",
    Charge => "charge",
});
symbols!(EffectKind {
    Attack => "attack", Immune => "immune", Execute => "execute", Convert => "convert",
    Mark => "mark", Freeze => "freeze", Burn => "burn", Stun => "stun",
    InnerFire => "inner-fire",
});
symbols!(CatalogKind {
    ThreePrime => "3p", SeventeenPrime => "17p", Grave => "grave", Wall => "wall",
    U1 => "u1", U2 => "u2", U3 => "u3", U4 => "u4",
    U5 => "u5", U6 => "u6", U7 => "u7", U8 => "u8",
    U9 => "u9", U10 => "u10", U11 => "u11", U12 => "u12",
    U12p => "u12p", U13 => "u13", U14 => "u14", U15 => "u15",
    U16 => "u16", U17 => "u17", U18 => "u18", U19 => "u19",
    U20 => "u20", U21 => "u21", U22 => "u22", U23 => "u23",
    U24 => "u24", U25 => "u25", U26 => "u26", U27 => "u27",
    U28 => "u28", Firelord => "firelord", Sage => "sage", Formless => "formless",
    Slayer => "slayer", Citadel => "citadel", Archmage => "archmage", S1 => "s1",
    S2 => "s2", S3 => "s3", S4 => "s4", S5 => "s5",
    S6 => "s6", S7 => "s7", S8 => "s8", S9 => "s9",
    S10 => "s10", S11 => "s11", S12 => "s12", S13 => "s13",
    S14 => "s14", S15 => "s15", S16 => "s16", Laoqian => "laoqian",
});
#[repr(u8)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KindText {
    Catalog(CatalogKind),
    Extension(Rc<str>),
}
impl From<&str> for KindText {
    fn from(s: &str) -> Self {
        CatalogKind::parse(s).map_or_else(|| Self::Extension(s.into()), Self::Catalog)
    }
}
impl AsRef<str> for KindText {
    fn as_ref(&self) -> &str {
        match self {
            Self::Catalog(k) => k.as_str(),
            Self::Extension(s) => s,
        }
    }
}
impl Hash for KindText {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.as_ref().hash(h)
    }
}
impl Serialize for KindText {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_ref())
    }
}
impl<'de> Deserialize<'de> for KindText {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Text;
        impl serde::de::Visitor<'_> for Text {
            type Value = KindText;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("棋种名称")
            }
            fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<KindText, E> {
                Ok(s.into())
            }
        }
        d.deserialize_str(Text)
    }
}
