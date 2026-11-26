//! 结算、预检和 AI 共用攻击分段。即使吸血鬼暴击率为一，也保留正式掷骰。
use crate::catalog::CombatRules;
use crate::model::Kind;

#[derive(Clone, Copy)]
pub struct Packet {
    pub damage: f64,
    pub probability: f64,
}

pub fn packet(damage: f64, probability: f64) -> Packet {
    Packet {
        damage,
        probability,
    }
}

pub fn vampire_rate(r: &CombatRules, kills: f64) -> f64 {
    r.vampire.base + r.vampire.per_kill * kills
}

pub struct Profile {
    cuts: [f64; 4],
    packets: [Packet; 3],
    count: usize,
}
impl Profile {
    pub fn cuts(&self) -> Option<&[f64]> {
        (self.count > 1).then(|| &self.cuts[..=self.count])
    }
    pub fn roll(&self, value: f64) -> f64 {
        self.packets[self.cuts[1..self.count].partition_point(|&cut| value >= cut)].damage
    }
    pub fn packets(self) -> impl Iterator<Item = Packet> {
        self.packets.into_iter().take(self.count)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Roll {
    Charger,
    SuperCritical,
    Vampire,
}
fn roll_for(kind: &Kind) -> Option<Roll> {
    if kind.is("1") {
        Some(Roll::Charger)
    } else if kind.is("u1") {
        Some(Roll::SuperCritical)
    } else if kind.is("u8") {
        Some(Roll::Vampire)
    } else {
        None
    }
}
pub fn random_attack(kind: &Kind) -> bool {
    roll_for(kind).is_some()
}

pub fn attack_profile(
    r: &CombatRules,
    kind: &Kind,
    amount: f64,
    kills: f64,
    base: bool,
) -> Profile {
    let zero = packet(0., 0.);
    let roll = roll_for(kind);
    if roll == Some(Roll::Charger) {
        let c = &r.charger;
        return Profile {
            count: 3,
            cuts: [0., c.heavy_chance, c.critical_chance, 1.],
            packets: [
                packet(amount + c.heavy_bonus, c.heavy_chance),
                packet(amount + c.bonus, c.critical_chance - c.heavy_chance),
                packet(amount, 1. - c.critical_chance),
            ],
        };
    }
    if roll == Some(Roll::SuperCritical) {
        let c = &r.super_critical;
        let end = c.lethal_chance + c.double_chance;
        return Profile {
            count: 3,
            cuts: [0., c.lethal_chance, end, 1.],
            packets: [
                packet(c.lethal_damage, c.lethal_chance),
                packet(amount * 2., c.double_chance),
                packet(amount, 1. - end),
            ],
        };
    }
    if roll == Some(Roll::Vampire) {
        let rate = vampire_rate(r, kills).min(1.);
        return Profile {
            count: 2,
            cuts: [0., rate, 1., 1.],
            packets: [packet(amount * 2., rate), packet(amount, 1. - rate), zero],
        };
    }
    Profile {
        count: 1,
        cuts: [0., 1., 1., 1.],
        packets: [
            packet(
                if base && kind.is("u27") {
                    r.miner_base_damage
                } else {
                    amount
                },
                1.,
            ),
            zero,
            zero,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thresholds_and_certain_critical_use_the_same_official_draw() {
        let c = crate::catalog::embedded().unwrap();
        let r = &c.combat.charger;
        let p = attack_profile(&c.combat, &Kind::Number(1), 20., 0., false);
        assert_eq!(p.roll(r.heavy_chance), 20. + r.bonus);
        assert_eq!(p.roll(r.critical_chance), 20.);
        let v = attack_profile(&c.combat, &Kind::Text("u8".into()), 11., 8., false);
        assert_eq!(v.cuts(), Some([0., 1., 1.].as_slice()));
        assert_eq!(v.roll(0.99), 22.);
        let base = attack_profile(&c.combat, &Kind::Text("u27".into()), 23., 0., true);
        assert!(base.cuts().is_none());
        assert_eq!(base.roll(0.), c.combat.miner_base_damage);
    }
}
