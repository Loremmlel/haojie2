//! 正式样本和同根对照的列索引与所有权。批次释放前，列引用的编码和标签始终存活。
use crate::learning::{
    encoding::{Bundle, Options},
    search::Supervision,
};
use serde_json::{Value, json};
use std::sync::Arc;

pub(super) enum Array {
    States(Arc<Bundle>),
    Records(Arc<Bundle>),
    Owners(Arc<Bundle>),
    Relations(Arc<Bundle>),
    StateIds(Arc<Bundle>),
    RecordIds(Arc<Bundle>),
    Features(Arc<Options>, usize),
    Ids(Arc<Options>, usize),
    Paths(Arc<Options>),
    Target(Arc<[f32]>),
}

pub(super) struct Record {
    pub metadata: Value,
    pub arrays: Vec<Array>,
}

pub(super) fn policy_arrays(
    arrays: &mut Vec<Array>,
    bundle: &Arc<Bundle>,
    labels: &[Supervision],
) -> Value {
    let start = arrays.len();
    arrays.reserve(6 + labels.len() * 4);
    arrays.extend([
        Array::States(bundle.clone()),
        Array::Records(bundle.clone()),
        Array::Owners(bundle.clone()),
        Array::Relations(bundle.clone()),
        Array::StateIds(bundle.clone()),
        Array::RecordIds(bundle.clone()),
    ]);
    let mut decisions = Vec::with_capacity(labels.len());
    for label in labels {
        let i = arrays.len();
        arrays.extend([
            Array::Features(label.options.clone(), label.target.len()),
            Array::Ids(label.options.clone(), label.target.len()),
            Array::Paths(label.options.clone()),
            Array::Target(label.target.clone()),
        ]);
        decisions.push(json!({"options":[i,i+1,i+2],"target":i+3,"weight":label.weight}));
    }
    json!({"bundle":(start..start+6).collect::<Vec<_>>(),"decisions":decisions})
}

#[derive(Default)]
pub(super) struct RecordBatch {
    pub metadata: Vec<u8>,
    pub arrays: Vec<Array>,
    pub features: Vec<u16>,
    pub count: usize,
}

impl RecordBatch {
    pub fn assemble(records: Vec<Record>) -> Result<Self, String> {
        let mut arrays = Vec::with_capacity(records.iter().map(|record| record.arrays.len()).sum());
        let mut metadata = Vec::with_capacity(records.len());
        for mut record in records {
            let offset = arrays.len();
            if offset != 0 {
                for field in ["sample", "comparison"] {
                    let Some(sample) = record.metadata.get_mut(field).filter(|s| !s.is_null())
                    else {
                        continue;
                    };
                    for index in sample["bundle"].as_array_mut().unwrap() {
                        *index = json!(index.as_u64().unwrap() as usize + offset);
                    }
                    for decision in sample["decisions"].as_array_mut().unwrap() {
                        for index in decision["options"].as_array_mut().unwrap() {
                            *index = json!(index.as_u64().unwrap() as usize + offset);
                        }
                        decision["target"] =
                            json!(decision["target"].as_u64().unwrap() as usize + offset);
                    }
                }
            }
            arrays.extend(record.arrays);
            metadata.push(record.metadata);
        }
        Ok(Self {
            count: metadata.len(),
            metadata: serde_json::to_vec(&metadata).map_err(|e| e.to_string())?,
            arrays,
            features: Vec::new(),
        })
    }
}
