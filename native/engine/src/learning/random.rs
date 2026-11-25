//! 与已保存 PCG64、NumPy 的有界抽样和 Dirichlet(0.3) 对应，全程由所属 Rust 线程执行。
mod ziggurat;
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
    fn numpy_bounded_gamma_and_shifted_exp_vectors() {
        let mut r = testing();
        assert_eq!(
            std::array::from_fn::<_, 5, _>(|_| r.simulation_seed()),
            [66316749, 2930678937, 2546691363, 231159515, 3904498326]
        );
        let expected = [
            0.001971830335662823,
            0.3095710380623145,
            0.0076195219705048325,
            0.5540701505280655,
            0.005084312580269966,
            0.0032284644772420826,
            0.11845468204594009,
        ];
        for (v, w) in r.dirichlet(7).into_iter().zip(expected) {
            assert!((v - w).abs() < 1e-14);
        }
        assert_eq!(r.state, 7319938573329922607306772083434381644);
        assert_eq!(
            [0., -0.0625, -0.5, -1., -2., -7., -88., -100.].map(|x| exp_shifted(x).to_bits()),
            [
                1065353216, 1064336736, 1058751896, 1052531377, 1040880981, 980355932, 4320708, 27
            ]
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
}

// 负 logits 的指数按 NumPy AVX2/FMA 的 Cody–Waite 约化与有理多项式舍入。
pub fn exp_shifted(x: f32) -> f32 {
    if x <= -103.97208 {
        return 0.;
    }
    let k = (x * std::f32::consts::LOG2_E).round_ties_even();
    let reduced = k.mul_add(-0.0000014286068, k.mul_add(-0.69314575, x));
    let numerator = [0.006757897, 0.05114512, 0.24736154, 0.7257665, 1.0]
        .into_iter()
        .fold(0.0005082763_f32, |p, c| p.mul_add(reduced, c));
    let denominator = 0.021595094_f32
        .mul_add(reduced, -0.27423355)
        .mul_add(reduced, 1.);
    let poly = numerator / denominator;
    let exponent = k as i32;
    let normal = f32::from_bits(
        poly.to_bits()
            .wrapping_add((exponent.max(-125) as u32) << 23),
    );
    if exponent < -125 {
        normal / (1_u32 << (-125 - exponent)) as f32
    } else {
        normal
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
        Ok(Self {
            state: integer(&value["state"]["state"])?,
            increment: integer(&value["state"]["inc"])?,
            has_uint32: value["has_uint32"].as_u64().unwrap_or(0) != 0,
            uinteger: value["uinteger"].as_u64().unwrap_or(0) as u32,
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

    fn exponential(&mut self) -> f64 {
        loop {
            let bits = self.next_u64() >> 3;
            let layer = bits as u8 as usize;
            let mantissa = bits >> 8;
            let x = mantissa as f64 * ziggurat::WIDTH[layer];
            if mantissa < ziggurat::LIMIT[layer] {
                return x;
            }
            if layer == 0 {
                return 7.69711747013105 - (-self.random()).ln_1p();
            }
            let low = ziggurat::DENSITY[layer];
            if (ziggurat::DENSITY[layer - 1] - low) * self.random() + low < (-x).exp() {
                return x;
            }
        }
    }
    fn gamma_noise(&mut self) -> f64 {
        loop {
            let u = self.random();
            let v = self.exponential();
            let (base, limit) = if u <= 0.7 {
                (u, v)
            } else {
                let y = -((1. - u) / 0.3).ln();
                (0.7 + 0.3 * y, v + y)
            };
            let x = base.powf(1. / 0.3);
            if x <= limit {
                return x;
            }
        }
    }
    pub fn dirichlet(&mut self, length: usize) -> Vec<f64> {
        let mut result: Vec<_> = (0..length).map(|_| self.gamma_noise()).collect();
        let inverse = 1. / result.iter().sum::<f64>();
        for v in &mut result {
            *v *= inverse;
        }
        result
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
