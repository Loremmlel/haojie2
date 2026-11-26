//! 在场单位与只读几何索引共用写入边界；分支第一次修改单位时丢弃本分支的索引。
use super::Unit;
use crate::geometry::PlacementQuery;
use serde::{Deserialize, Serialize};
use std::{
    cell::OnceCell,
    ops::{Deref, DerefMut},
};
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Units {
    pieces: Vec<Unit>,
    #[serde(skip)]
    index: OnceCell<PlacementQuery>,
}
impl Units {
    pub fn placement(&self) -> &PlacementQuery {
        self.index
            .get_or_init(|| PlacementQuery::build(&self.pieces))
    }
}
impl Deref for Units {
    type Target = Vec<Unit>;
    fn deref(&self) -> &Vec<Unit> {
        &self.pieces
    }
}
impl DerefMut for Units {
    fn deref_mut(&mut self) -> &mut Vec<Unit> {
        self.index.take();
        &mut self.pieces
    }
}
impl From<Vec<Unit>> for Units {
    fn from(pieces: Vec<Unit>) -> Self {
        Self {
            pieces,
            index: OnceCell::new(),
        }
    }
}
impl IntoIterator for Units {
    type Item = Unit;
    type IntoIter = std::vec::IntoIter<Unit>;
    fn into_iter(self) -> Self::IntoIter {
        self.pieces.into_iter()
    }
}
impl<'a> IntoIterator for &'a Units {
    type Item = &'a Unit;
    type IntoIter = std::slice::Iter<'a, Unit>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a> IntoIterator for &'a mut Units {
    type Item = &'a mut Unit;
    type IntoIter = std::slice::IterMut<'a, Unit>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use crate::{catalog, geometry, model::Point, resolution, runtime};
    #[test]
    fn cached_occupancy_and_row_rights_follow_the_edited_branch() {
        let c = catalog::embedded().unwrap();
        let mut s = runtime::create(19, false, &c).unwrap();
        let at = Point { x: 4., y: 9. };
        for (kind, id) in [("u25", "a"), ("u25", "b")] {
            let u = resolution::template(&s, kind, 1, at, id, &c);
            s.units.push(u);
        }
        let mut large = resolution::template(&s, "5", 1, at, "large", &c);
        large.size = 2.;
        assert!(geometry::deployment_rows(&s, 1).contains(&9));
        assert!(!geometry::can_place(&s, &large, at, &c));
        let mut branch = s.fork();
        branch.units[0].y = 8.;
        assert!(!geometry::deployment_rows(&branch, 1).contains(&9));
        branch.units[1].y = 8.;
        assert!(geometry::can_place(&branch, &large, at, &c));
        assert!(!geometry::can_place(&s, &large, at, &c));
        assert!(geometry::deployment_rows(&s, 1).contains(&9));
    }
}
