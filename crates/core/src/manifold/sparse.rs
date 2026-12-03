/// A square sparse matrix in compressed rows, columns ascending within a row.
#[derive(Debug, Clone, PartialEq)]
pub struct Sparse {
    /// Row `i` is entries `starts[i]..starts[i + 1]`.
    pub starts: Vec<usize>,
    pub columns: Vec<u32>,
    pub values: Vec<f64>,
}

impl Sparse {
    pub(super) fn from_rows(rows: impl IntoIterator<Item = Vec<(u32, f64)>>) -> Self {
        let mut out = Self {
            starts: vec![0],
            columns: Vec::new(),
            values: Vec::new(),
        };
        for row in rows {
            for (j, v) in row {
                out.columns.push(j);
                out.values.push(v);
            }
            out.starts.push(out.columns.len());
        }
        out
    }

    pub fn n_rows(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let r = self.starts[i]..self.starts[i + 1];
        let values = self.values[r.clone()].iter().copied();
        self.columns[r].iter().map(|&j| j as usize).zip(values)
    }
}
