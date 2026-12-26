//! 与已保存 PCG64、NumPy 的有界抽样 对应，全程由所属 Rust 线程执行。
use serde_json::{Value, json};

#[cfg(test)]
pub(crate) fn testing() -> Random {
    Random::from_value(&json!({"bit_generator":"PCG64", "state": {
        "state":"160078363690744033601390112987726904141",
        "inc":"17686443629577124697969402389330893883"
    }, "has_uint32":0, "uinteger":0}))
    .unwrap()
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg64_matches_numpy_raw_words_and_uint32_cache() {
        let expected = [
            12587170189557361101_u64,
            992822559630912803,
            4064922177151560342,
            3401059606364785669,
            3244891138370822358,
        ];
        let mut rng = testing();
        for word in expected {
            assert_eq!(rng.next_u64(), word);
        }
        let mut rng = testing();
        assert_eq!(rng.next_u32(), expected[0] as u32);
        assert_eq!(rng.next_u64(), expected[1]);
        assert_eq!(rng.next_u32(), (expected[0] >> 32) as u32);
        assert_eq!(rng.next_u64(), expected[2]);
    }

    #[test]
    fn numpy_bounded_seed_vectors() {
        let mut r = testing();
        assert_eq!(
            std::array::from_fn::<_, 5, _>(|_| r.simulation_seed()),
            [66316749, 2930678937, 2546691363, 231159515, 3904498326]
        );
    }

    #[test]
    fn pcg64_snapshot_restores_full_state_and_choice_consumption() {
        let mut rng = testing();
        rng.next_u32();
        let snapshot = rng.snapshot();
        let mut restored = Random::from_value(&snapshot).unwrap();
        assert_eq!(restored.next_u32(), rng.next_u32());
        assert_eq!(restored.random(), rng.random());
        let mut single = rng.clone();
        assert_eq!(rng.choice(&[0.0, 1.0, 0.0]).unwrap(), 1);
        single.random();
        assert_eq!(single.snapshot(), rng.snapshot());
    }

    #[test]
    fn pcg64_rejects_invalid_streams_before_sampling() {
        // 零状态合法，零增量会让拒绝采样永远只能取得零。
        let mut value = json!({"bit_generator":"PCG64","state":{"state":0,"inc":1}});
        let first = Random::from_value(&value).unwrap().snapshot();
        assert_eq!(first["has_uint32"], 0);
        assert_eq!(first["uinteger"], 0);
        for inc in [json!(0), json!("2"), json!([4, 1])] {
            value["state"]["inc"] = inc;
            assert!(Random::from_value(&value).is_err());
        }
        value["state"]["inc"] = json!([1, 0]);
        value["has_uint32"] = json!(1);
        assert!(Random::from_value(&value).is_err());
        value["uinteger"] = json!(u32::MAX);
        assert_eq!(Random::from_value(&value).unwrap().next_u32(), u32::MAX);
        for flag in [json!(2), json!(-1), json!(true), Value::Null] {
            value["has_uint32"] = flag;
            assert!(Random::from_value(&value).is_err());
        }
        value["has_uint32"] = json!(0);
        for cache in [json!(1_u64 << 32), json!(-1), json!("2")] {
            value["uinteger"] = cache;
            assert!(Random::from_value(&value).is_err());
        }
    }
}

#[derive(Clone)]
pub struct Random {
    state: u128,
    increment: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Random {
    pub fn from_value(value: &Value) -> Result<Self, String> {
        fn integer(value: &Value) -> Result<u128, String> {
            if let Some([low, high]) = value.as_array().map(Vec::as_slice) {
                Ok(u128::from(high.as_u64().ok_or("PCG64 高位无效")?) << 64
                    | u128::from(low.as_u64().ok_or("PCG64 低位无效")?))
            } else if let Some(text) = value.as_str() {
                text.parse().map_err(|_| "PCG64 十进制状态无效".into())
            } else if let Some(number) = value.as_u64() {
                Ok(number.into())
            } else {
                Err("PCG64 的 128 位状态必须通过字符串传入".into())
            }
        }
        if value["bit_generator"] != "PCG64" {
            return Err("仅支持 NumPy PCG64 状态".into());
        }
        let increment = integer(&value["state"]["inc"])?;
        // PCG64 的流增量必须为奇数。全零状态配零增量会卡在 simulation_seed 的拒绝采样中。
        if increment & 1 == 0 {
            return Err("PCG64 流增量必须为奇数".into());
        }
        let has_uint32 = match value.get("has_uint32") {
            None => false,
            Some(flag) => match flag.as_u64() {
                Some(0) => false,
                Some(1) => true,
                _ => return Err("PCG64 半字标记无效".into()),
            },
        };
        let uinteger = match value.get("uinteger") {
            None if !has_uint32 => 0,
            cache => cache
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("PCG64 半字缓存无效")?,
        };
        Ok(Self {
            state: integer(&value["state"]["state"])?,
            increment,
            has_uint32,
            uinteger,
        })
    }

    pub fn snapshot(&self) -> Value {
        json!({"bit_generator":"PCG64", "state": {
            "state":[self.state as u64,(self.state >> 64) as u64], "inc":[self.increment as u64,(self.increment >> 64) as u64]
        }, "has_uint32":u8::from(self.has_uint32), "uinteger":self.uinteger})
    }

    pub fn next_u64(&mut self) -> u64 {
        // NumPy 的 XSL-RR 先更新状态；不能换成 DXSM 或输出旧状态。
        const MULTIPLIER: u128 = ((2549297995355413924_u128) << 64) | 4865540595714422341;
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(self.increment);
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let value = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (value >> 32) as u32;
        value as u32
    }

    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    pub fn simulation_seed(&mut self) -> u32 {
        // Lemire 的 32 位乘高算法，对应 integers(1, 2**32)，保留半字缓存。
        loop {
            let product = u64::from(self.next_u32()) * u64::from(u32::MAX);
            if product as u32 != 0 {
                return (product >> 32) as u32 + 1;
            }
        }
    }

    pub fn choice(&mut self, probabilities: &[f64]) -> Result<usize, String> {
        if probabilities.is_empty() {
            return Err("不能从空概率分布抽样".into());
        }
        let mut cdf = Vec::with_capacity(probabilities.len());
        let mut total = 0.0;
        for value in probabilities {
            if !value.is_finite() || *value < 0.0 {
                return Err("概率分布无效".into());
            }
            total += value;
            cdf.push(total);
        }
        if total <= 0.0 {
            return Err("概率分布总质量为零".into());
        }
        for value in &mut cdf {
            *value /= total;
        }
        let uniform = self.random();
        Ok(cdf.partition_point(|value| *value <= uniform))
    }
}
