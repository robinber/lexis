//! Shared-prefix CTC search over normalized acoustic frames.
//!
//! Build one [`Search`] for each vocabulary. Feed it ordered blocks of retained
//! frames, then read the best raw paths in dictionary order. The caller owns
//! blank filtering, score normalization and ranking. Dropping the search
//! releases the vocabulary and all state.
//!
//! ```
//! use lexis_search::{Algorithm, Boundary, Frame, Search};
//! let mut search = Search::new(&[vec![1, 2]], 3, 0, Algorithm::Exact)?;
//! search.update(Boundary::Carry, &[Frame::new(1, vec![-4., 0., -3.])?])?;
//! search.update(Boundary::Carry, &[Frame::new(3, vec![-4., -3., 0.])?])?;
//! let hit = search.hits().next().flatten().unwrap();
//! assert_eq!((hit.start, hit.end), (1, 3));
//! # Ok::<(), lexis_search::InvalidInput>(())
//! ```

use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroUsize;

#[cfg(test)]
mod tests;

/// One search strategy per dictionary. Streaming uses exact search.
#[derive(Clone, Copy, Debug)]
pub enum Algorithm {
    /// Share all identical prefixes without pruning.
    Exact,
    /// Keep a separate path per spelling for offline comparisons.
    Flat,
    /// Experimental offline limit on prefixes that can continue to the next frame.
    Beam(NonZeroUsize),
}

/// How a block relates to the previous input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Start an independent recording, discarding all previous paths.
    Clip,
    /// Continue the current recording, including incomplete paths.
    Carry,
    /// Forget incomplete paths while preserving completed hits and offsets.
    Cut,
}

/// An invalid dictionary, acoustic frame or block.
#[derive(Debug)]
pub struct InvalidInput(&'static str);

impl fmt::Display for InvalidInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for InvalidInput {}

/// An acoustic frame with its original index before blank filtering.
pub struct Frame {
    index: u32,
    scores: Vec<f64>,
}

fn invalid_scores(scores: &[f64]) -> bool {
    scores.iter().any(|x| !x.is_finite() || *x > 0.)
}

impl Frame {
    /// Take ownership of one vector of log probabilities.
    ///
    /// # Errors
    ///
    /// Rejects positive or nonfinite scores, and widths outside 2..=65,536.
    pub fn new(index: u32, scores: Vec<f64>) -> Result<Self, InvalidInput> {
        if !(2..=65536).contains(&scores.len()) || invalid_scores(&scores) {
            return Err(InvalidInput("invalid acoustic frame"));
        }
        Ok(Self { index, scores })
    }
}

/// A completed path with inclusive coordinates in the original frame stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Sum of log probabilities, including blanks between labels.
    pub sum: f64,
    /// Number of nonblank frames supporting the match.
    pub count: u32,
    /// First frame of the path.
    pub start: u32,
    /// Last frame of the path.
    pub end: u32,
}

const NO_HIT: Hit = Hit {
    sum: f64::NEG_INFINITY,
    count: 0,
    start: 0,
    end: 0,
};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Path {
    sum: f64,
    count: u32,
    start: u32,
}

const MISSING: Path = Path {
    sum: f64::NEG_INFINITY,
    count: 0,
    start: 0,
};

impl Path {
    fn prefer(self, alternative: Self) -> Self {
        if alternative.sum > self.sum {
            alternative
        } else {
            self
        }
    }
}

#[derive(Clone, Copy)]
struct State {
    label: Path,
    gap: Path,
}

const EMPTY: State = State {
    label: MISSING,
    gap: MISSING,
};

impl State {
    fn score(self) -> f64 {
        self.label.sum.max(self.gap.sum)
    }

    fn advance(self, parent: Self, skip: bool, label_score: f64, blank_score: f64) -> Self {
        // On ties, stay beats step, which beats skipping a blank. The
        // repeated-label case always goes through an explicit blank.
        let mut label = self.label.prefer(parent.gap);
        if skip {
            label = label.prefer(parent.label);
        }
        let mut gap = self.gap.prefer(self.label);
        label.sum += label_score;
        label.count += 1;
        gap.sum += blank_score;
        Self { label, gap }
    }
}

struct Node {
    parent: usize,
    token: usize,
    skip: bool,
}

struct Beam {
    budget: usize,
    children: Vec<Vec<usize>>,
    active: Vec<usize>,
    pending: Vec<(usize, State)>,
}

impl Beam {
    fn new(nodes: &[Node], budget: usize) -> Self {
        let mut children = vec![Vec::new(); nodes.len()];
        for (i, node) in nodes.iter().enumerate().skip(1) {
            children[node.parent].push(i);
        }
        Self {
            budget,
            children,
            active: Vec::with_capacity(budget.min(nodes.len())),
            pending: Vec::with_capacity(nodes.len()),
        }
    }

    fn step(&mut self, search: &mut Search, index: u32, scores: &[f64]) {
        // A prefix can stay alive or grow by one token. The empty prefix
        // can always start a new match. Visit each child exactly once.
        self.pending.clear();
        for &i in &self.active {
            let state = search.advance(i, index, scores);
            if state.score().is_finite() {
                self.pending.push((i, state));
            }
        }
        for &parent in std::iter::once(&0).chain(&self.active) {
            for &i in &self.children[parent] {
                if search.states[i].score() == f64::NEG_INFINITY {
                    let state = search.advance(i, index, scores);
                    if state.score().is_finite() {
                        self.pending.push((i, state));
                    }
                }
            }
        }
        // Completed hits above survive pruning. Only the next frame's
        // active set is bounded. Break equal raw scores by node index.
        if self.pending.len() > self.budget {
            self.pending.select_nth_unstable_by(self.budget, |a, b| {
                b.1.score().total_cmp(&a.1.score()).then(a.0.cmp(&b.0))
            });
            self.pending.truncate(self.budget);
        }
        for i in self.active.drain(..) {
            search.states[i] = EMPTY;
        }
        for &(i, state) in &self.pending {
            search.states[i] = state;
            self.active.push(i);
        }
    }
}

/// Search state bounded by vocabulary size, independent of recording duration.
pub struct Search {
    width: usize,
    last: Option<u32>,
    nodes: Vec<Node>,
    terminals: Vec<usize>,
    states: Vec<State>,
    best: Vec<Hit>,
    beam: Option<Beam>,
}

fn bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

impl Search {
    /// Build an immutable dictionary with fresh path state.
    ///
    /// # Errors
    ///
    /// Rejects empty dictionaries or spellings, invalid labels, and more than
    /// 65,536 terms or one million labels. Terms must exclude the blank.
    pub fn new(
        terms: &[Vec<usize>],
        width: usize,
        blank: usize,
        mode: Algorithm,
    ) -> Result<Self, InvalidInput> {
        if !(1..=65536).contains(&terms.len()) || !(2..=65536).contains(&width) || blank >= width {
            return Err(InvalidInput("invalid dictionary dimensions or blank index"));
        }
        let mut remaining = 1_000_000;
        for term in terms {
            if term.is_empty()
                || term.len() > remaining
                || term.iter().any(|&t| t >= width || t == blank)
            {
                return Err(InvalidInput("invalid dictionary term or token count"));
            }
            remaining -= term.len();
        }
        let mut nodes = vec![Node {
            parent: 0,
            token: blank,
            skip: false,
        }];
        let mut terminals = Vec::with_capacity(terms.len());
        let mut edges = HashMap::new();
        for term in terms {
            let mut parent = 0;
            for &token in term {
                let mut add = || {
                    let skip = nodes[parent].token != token;
                    nodes.push(Node {
                        parent,
                        token,
                        skip,
                    });
                    nodes.len() - 1
                };
                parent = match mode {
                    Algorithm::Flat => add(),
                    _ => *edges.entry((parent, token)).or_insert_with(add),
                };
            }
            terminals.push(parent);
        }
        nodes.shrink_to_fit();
        Ok(Self {
            width,
            last: None,
            terminals,
            states: vec![EMPTY; nodes.len()],
            best: vec![NO_HIT; nodes.len()],
            beam: match mode {
                Algorithm::Beam(k) => Some(Beam::new(&nodes, k.get())),
                _ => None,
            },
            nodes,
        })
    }

    /// Number of non-root prefixes maintained by this search.
    pub fn prefix_count(&self) -> usize {
        self.nodes.len() - 1
    }

    /// The best completed path per dictionary entry, in original order.
    /// Returns `None` for each entry with no complete path.
    pub fn hits(&self) -> impl ExactSizeIterator<Item = Option<Hit>> + '_ {
        self.terminals.iter().map(|&i| {
            let hit = self.best[i];
            (hit.count != 0).then_some(hit)
        })
    }

    /// Estimated persistent storage including reserved capacities. Excludes
    /// frame buffers, temporary construction maps and allocator bookkeeping.
    pub fn owned_bytes(&self) -> usize {
        size_of::<Self>()
            + bytes(&self.nodes)
            + bytes(&self.terminals)
            + bytes(&self.states)
            + bytes(&self.best)
            + self.beam.as_ref().map_or(0, |beam| {
                bytes(&beam.children)
                    + beam.children.iter().map(bytes).sum::<usize>()
                    + bytes(&beam.active)
                    + bytes(&beam.pending)
            })
    }

    fn advance(&mut self, i: usize, index: u32, scores: &[f64]) -> State {
        let node = &self.nodes[i];
        let next = self.states[i].advance(
            self.states[node.parent],
            node.skip,
            scores[node.token],
            scores[self.nodes[0].token],
        );
        // Earliest end wins ties. Only normalize after maximizing the raw sum.
        if next.label.sum > self.best[i].sum {
            self.best[i] = Hit {
                sum: next.label.sum,
                count: next.label.count,
                start: next.label.start,
                end: index,
            };
        }
        next
    }

    fn cut(&mut self) {
        self.states.fill(EMPTY);
        if let Some(b) = &mut self.beam {
            b.active.clear();
        }
    }

    /// Start a fresh utterance with this dictionary.
    pub fn clear(&mut self) {
        self.cut();
        self.best.fill(NO_HIT);
        self.last = None;
    }

    fn validate_index(
        boundary: Boundary,
        last: &mut Option<u32>,
        index: u32,
    ) -> Result<(), InvalidInput> {
        if last.is_some_and(|prev| index <= prev)
            || (boundary != Boundary::Clip && index == u32::MAX)
        {
            return Err(InvalidInput("overlapping or exhausted frame indices"));
        }
        *last = Some(index);
        Ok(())
    }

    fn run_frames<'a>(
        &mut self,
        boundary: Boundary,
        last: Option<u32>,
        frames: impl IntoIterator<Item = (u32, &'a [f64])>,
    ) {
        match boundary {
            Boundary::Clip => self.clear(),
            Boundary::Cut => self.cut(),
            Boundary::Carry => {}
        }
        self.last = last;
        let mut beam = self.beam.take();
        for (index, scores) in frames {
            self.states[0].gap = Path {
                sum: 0.0,
                count: 0,
                start: index,
            };
            if let Some(b) = &mut beam {
                b.step(self, index, scores);
            } else {
                // Children have larger indices than their parents. Updating
                // backwards reads only states from the preceding frame.
                for i in (1..self.nodes.len()).rev() {
                    self.states[i] = self.advance(i, index, scores);
                }
            }
        }
        self.beam = beam;
    }

    /// Advance the search with retained frames in their original coordinates.
    /// Indices may skip frames removed by the caller's blank filter.
    ///
    /// # Errors
    ///
    /// Leaves the state unchanged if any frame has a different vocabulary width
    /// or the indices overlap, decrease or exhaust the streaming index space.
    pub fn update(&mut self, boundary: Boundary, frames: &[Frame]) -> Result<(), InvalidInput> {
        let mut last = if boundary == Boundary::Clip {
            None
        } else {
            self.last
        };
        // At most u32::MAX frames can contribute to one path's support.
        if frames.len() > 1_000_000 {
            return Err(InvalidInput("too many frames in block"));
        }
        for frame in frames {
            if frame.scores.len() != self.width {
                return Err(InvalidInput("wrong number of scores"));
            }
            Self::validate_index(boundary, &mut last, frame.index)?;
        }
        self.run_frames(
            boundary,
            last,
            frames
                .iter()
                .map(|frame| (frame.index, frame.scores.as_slice())),
        );
        Ok(())
    }

    /// Advance the search with retained frame slices in their original coordinates.
    /// Indices may skip frames removed by the caller's blank filter.
    ///
    /// # Errors
    ///
    /// Leaves the state unchanged if the block exceeds one million frames,
    /// `scores` does not match `indices.len() * width`, any score is positive
    /// or nonfinite, or the indices overlap, decrease or exhaust the streaming
    /// index space.
    pub fn update_slice(
        &mut self,
        boundary: Boundary,
        indices: &[u32],
        scores: &[f64],
    ) -> Result<(), InvalidInput> {
        if indices.len() > 1_000_000 {
            return Err(InvalidInput("too many frames in block"));
        }
        let expected = indices
            .len()
            .checked_mul(self.width)
            .ok_or(InvalidInput("wrong number of scores"))?;
        if scores.len() != expected {
            return Err(InvalidInput("wrong number of scores"));
        }
        let mut last = if boundary == Boundary::Clip {
            None
        } else {
            self.last
        };
        for (&index, frame_scores) in indices.iter().zip(scores.chunks_exact(self.width)) {
            if invalid_scores(frame_scores) {
                return Err(InvalidInput("invalid acoustic frame"));
            }
            Self::validate_index(boundary, &mut last, index)?;
        }
        self.run_frames(
            boundary,
            last,
            indices.iter().copied().zip(scores.chunks_exact(self.width)),
        );
        Ok(())
    }
}
