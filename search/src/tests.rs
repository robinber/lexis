use super::*;

fn frame(index: u32, scores: [f64; 3]) -> Frame {
    Frame::new(index, scores.into()).unwrap()
}

fn run(terms: &[Vec<usize>], blank: usize, mode: Algorithm, frames: &[Frame]) -> Vec<Option<Hit>> {
    let mut search = Search::new(terms, 3, blank, mode).unwrap();
    search.update(Boundary::Clip, frames).unwrap();
    search.hits().collect()
}

fn hit(sum: f64, count: u32, start: u32, end: u32) -> Option<Hit> {
    Some(Hit {
        sum,
        count,
        start,
        end,
    })
}

#[test]
fn repeat_requires_gap_and_aliases_keep_original_frame_indices() {
    let terms = [vec![0], vec![0, 0], vec![0, 2], vec![0]];
    let frames = [
        frame(3, [-1., -9., -6.]),
        frame(7, [-9., -2., -1.]),
        frame(10, [-1., -8., -9.]),
    ];
    let expected = [
        hit(-1.0, 1, 3, 3),
        hit(-4.0, 2, 3, 10),
        hit(-2.0, 2, 3, 7),
        hit(-1.0, 1, 3, 3),
    ];
    for mode in [
        Algorithm::Flat,
        Algorithm::Exact,
        Algorithm::Beam(NonZeroUsize::new(3).unwrap()),
    ] {
        assert_eq!(run(&terms, 1, mode, &frames), expected);
        assert_eq!(run(&terms, 1, mode, &frames[..2])[1], None);
    }
    assert_eq!(
        Search::new(&terms, 3, 1, Algorithm::Flat)
            .unwrap()
            .prefix_count(),
        6
    );
    assert_eq!(
        Search::new(&terms, 3, 1, Algorithm::Exact)
            .unwrap()
            .prefix_count(),
        3
    );
}

#[test]
fn carry_across_any_split_including_blank_and_repeated_labels() {
    let terms = [vec![1, 1], vec![1, 2], vec![1], vec![1, 1]];
    let frames = [
        frame(0, [-5., -1., -4.]),
        frame(2, [-1., -2., -5.]),
        frame(3, [-4., -1., -3.]),
        frame(6, [-5., -8., -1.]),
    ];
    let mut search = Search::new(&terms, 3, 0, Algorithm::Exact).unwrap();
    let bytes = search.owned_bytes();
    let expected = run(&terms, 0, Algorithm::Flat, &frames);
    for i in 0..=frames.len() {
        for j in i..=frames.len() {
            search.update(Boundary::Clip, &frames[..i]).unwrap();
            search.update(Boundary::Carry, &frames[i..j]).unwrap();
            search.update(Boundary::Carry, &frames[j..]).unwrap();
            assert!(search.hits().eq(expected.iter().copied()));
            assert_eq!(search.owned_bytes(), bytes);
        }
    }
    search.update(Boundary::Clip, &frames[..2]).unwrap();
    search.update(Boundary::Cut, &frames[2..]).unwrap();
    assert_eq!(search.hits().next(), Some(None));
    assert_eq!(search.hits().nth(2), Some(hit(-1., 1, 0, 0)));
    search.clear();
    assert!(search.hits().all(|hit| hit.is_none()));
}

#[test]
fn invalid_inputs_leave_the_search_intact() {
    for bad in [vec![], vec![vec![]], vec![vec![3]], vec![vec![0]]] {
        assert!(Search::new(&bad, 3, 0, Algorithm::Exact).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.] {
        assert!(Frame::new(0, vec![bad, 0., 0.]).is_err());
    }
    let mut search = Search::new(&[vec![1, 2]], 3, 0, Algorithm::Exact).unwrap();
    search
        .update(Boundary::Carry, &[frame(1, [-3., 0., -5.])])
        .unwrap();
    let wrong = Frame::new(2, vec![-3., 0.]).unwrap();
    assert!(search.update(Boundary::Clip, &[wrong]).is_err());
    assert!(
        search
            .update(Boundary::Cut, &[frame(1, [-2., -4., 0.])])
            .is_err()
    );
    assert!(
        search
            .update(
                Boundary::Carry,
                &[frame(2, [-2., 0., -4.]), frame(1, [-2., -4., 0.])]
            )
            .is_err()
    );
    search
        .update(Boundary::Carry, &[frame(3, [-2., -4., 0.])])
        .unwrap();
    assert_eq!(search.hits().next(), Some(hit(0., 2, 1, 3)));
}

#[test]
fn pruning_only_limits_continuations() {
    let terms = [vec![1, 2], vec![2, 1], vec![2]];
    let frames = [
        frame(0, [-5., -1., -1.]),
        frame(1, [-5., -1., -1.]),
        frame(2, [-5., -9., 0.]),
    ];
    let small = run(&terms, 0, Algorithm::Beam(NonZeroUsize::MIN), &frames);
    assert_eq!(small, [hit(-1., 2, 1, 2), None, hit(0., 1, 2, 2)]);
    assert_eq!(
        run(&terms, 0, Algorithm::Exact, &frames)[1],
        hit(-2., 2, 0, 1)
    );
}
#[test]
fn ties_prefer_stay_then_step_then_skip() {
    let path = |start| Path {
        sum: -1.,
        count: 2,
        start,
    };
    let parent = State {
        label: path(1),
        gap: path(2),
    };
    let child = State {
        label: path(3),
        gap: path(4),
    };
    let stays = child.advance(parent, true, -2., -3.);
    assert_eq!((stays.label.start, stays.gap.start), (3, 4));
    assert_eq!((stays.label.count, stays.gap.count), (3, 2));
    let steps = EMPTY.advance(parent, true, -2., -3.);
    assert_eq!(steps.label.start, 2);
}

#[test]
fn flat_shared_and_unlimited_beam_agree_with_many_ties() {
    let terms = [vec![1, 2, 1], vec![1, 2], vec![1, 1], vec![1], vec![2, 2]];
    for mut pattern in 0..3_usize.pow(5) {
        let frames: Vec<_> = (0..5)
            .map(|t| {
                let mut scores = vec![-3.; 3];
                scores[pattern % 3] = 0.;
                pattern /= 3;
                Frame::new(t, scores).unwrap()
            })
            .collect();
        let flat = run(&terms, 0, Algorithm::Flat, &frames);
        assert_eq!(flat, run(&terms, 0, Algorithm::Exact, &frames));
        assert_eq!(
            flat,
            run(
                &terms,
                0,
                Algorithm::Beam(NonZeroUsize::new(6).unwrap()),
                &frames
            )
        );
    }
}

#[test]
fn update_slice_matches_update_across_modes_and_boundaries() {
    let terms = [vec![1, 1], vec![1, 2], vec![1], vec![2, 1]];
    let frames = [
        frame(0, [-5., -1., -4.]),
        frame(2, [-1., -2., -5.]),
        frame(3, [-4., -1., -3.]),
        frame(6, [-5., -8., -1.]),
        frame(8, [-4., -1., -6.]),
    ];
    let flatten = |slice: &[Frame]| -> (Vec<u32>, Vec<f64>) {
        let mut indices = Vec::with_capacity(slice.len());
        let mut scores = Vec::with_capacity(slice.len() * 3);
        for f in slice {
            indices.push(f.index);
            scores.extend_from_slice(&f.scores);
        }
        (indices, scores)
    };
    for mode in [
        Algorithm::Flat,
        Algorithm::Exact,
        Algorithm::Beam(NonZeroUsize::new(2).unwrap()),
    ] {
        for boundary in [Boundary::Carry, Boundary::Cut, Boundary::Clip] {
            for split in 0..=frames.len() {
                let mut ref_search = Search::new(&terms, 3, 0, mode).unwrap();
                let mut slice_search = Search::new(&terms, 3, 0, mode).unwrap();

                ref_search.update(Boundary::Clip, &frames[..split]).unwrap();
                let (idx_head, scores_head) = flatten(&frames[..split]);
                slice_search
                    .update_slice(Boundary::Clip, &idx_head, &scores_head)
                    .unwrap();
                assert_eq!(
                    slice_search.hits().collect::<Vec<_>>(),
                    ref_search.hits().collect::<Vec<_>>()
                );

                ref_search.update(boundary, &frames[split..]).unwrap();
                let (idx_tail, scores_tail) = flatten(&frames[split..]);
                slice_search
                    .update_slice(boundary, &idx_tail, &scores_tail)
                    .unwrap();
                assert_eq!(
                    slice_search.hits().collect::<Vec<_>>(),
                    ref_search.hits().collect::<Vec<_>>()
                );
            }
        }
    }
}

#[test]
fn update_slice_errors_leave_state_intact() {
    let terms = [vec![1, 2], vec![2]];
    for mode in [
        Algorithm::Exact,
        Algorithm::Beam(NonZeroUsize::new(1).unwrap()),
    ] {
        let mut search = Search::new(&terms, 3, 0, mode).unwrap();
        search
            .update_slice(Boundary::Carry, &[1], &[-3., 0., -5.])
            .unwrap();
        assert_eq!(search.hits().collect::<Vec<_>>(), [None, hit(-5., 1, 1, 1)]);

        // Bad score length (too few, too many, overflow-like)
        assert!(
            search
                .update_slice(Boundary::Clip, &[2], &[-3., 0.])
                .is_err()
        );
        assert!(
            search
                .update_slice(Boundary::Carry, &[2], &[-3., 0., -1., -2.])
                .is_err()
        );
        assert!(
            search
                .update_slice(Boundary::Carry, &[2, 3], &[-3., 0., -1.])
                .is_err()
        );

        // Non-finite or positive scores (including second frame in block)
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.1] {
            assert!(
                search
                    .update_slice(Boundary::Clip, &[2, 3], &[-3., 0., -5., -2., bad, -1.])
                    .is_err()
            );
        }

        // Non-monotonic or exhausted indices, even with Clip on second frame
        assert!(
            search
                .update_slice(Boundary::Cut, &[1], &[-2., -4., 0.])
                .is_err()
        );
        assert!(
            search
                .update_slice(Boundary::Carry, &[3, 2], &[-2., 0., -4., -2., -4., 0.])
                .is_err()
        );
        assert!(
            search
                .update_slice(Boundary::Carry, &[u32::MAX], &[-2., -4., 0.])
                .is_err()
        );

        // Prior partial state for [1, 2] must still be intact and able to complete!
        search
            .update_slice(Boundary::Carry, &[3], &[-2., -4., 0.])
            .unwrap();
        assert_eq!(
            search.hits().collect::<Vec<_>>(),
            [hit(0., 2, 1, 3), hit(0., 1, 3, 3)]
        );
    }
}

fn assert_beam_invariants(search: &Search, initial_bytes: usize) {
    let beam = search.beam.as_ref().unwrap();
    assert!(beam.active.len() <= beam.budget);
    assert_eq!(search.owned_bytes(), initial_bytes);

    let mut seen = vec![false; search.nodes.len()];
    for &node in &beam.active {
        assert!(node > 0 && node < search.nodes.len());
        assert!(!seen[node], "duplicate active node {node}");
        seen[node] = true;
        assert!(
            search.states[node].score().is_finite(),
            "non-finite active node {node}"
        );
    }
    for (node, &is_active) in seen.iter().enumerate().skip(1) {
        if !is_active {
            assert_eq!(search.states[node].score(), f64::NEG_INFINITY);
        }
    }
}

#[test]
fn beam_underflow_does_not_duplicate_active_nodes_or_evict_peers() {
    let terms = [
        vec![1, 2],
        vec![1, 3],
        vec![1, 2, 1],
        vec![1, 2, 3],
        vec![1, 2, 4],
        vec![1, 3, 2],
    ];
    let frames = [
        Frame::new(0, vec![0.0, -1e308, -1.0, -1.0, -1.0]).unwrap(),
        Frame::new(1, vec![0.0, -1e308, 0.0, -1e308, -1e308]).unwrap(),
        Frame::new(2, vec![-1e308, -1e308, -1e308, -1e308, -1e308]).unwrap(),
        Frame::new(3, vec![-1e308, -1.5e308, 0.0, -1e307, -1e308]).unwrap(),
        Frame::new(4, vec![0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
    ];

    let mut search =
        Search::new(&terms, 5, 0, Algorithm::Beam(NonZeroUsize::new(2).unwrap())).unwrap();
    let initial_bytes = search.owned_bytes();

    // First verify end-to-end public behavior in a single block:
    // node 3 ([1, 3]) survives frame 3 to complete [1, 3, 2] on frame 4,
    // and persistent storage never grows past its initial capacity.
    search.update(Boundary::Clip, &frames).unwrap();
    assert_eq!(search.owned_bytes(), initial_bytes);
    assert_eq!(
        search.hits().collect::<Vec<_>>(),
        [
            hit(-1e308, 2, 0, 1),
            hit(-1.1e308, 2, 2, 3),
            hit(-1e308, 3, 2, 4),
            hit(-1e308, 3, 2, 4),
            hit(-1e308, 3, 2, 4),
            hit(-1.1e308, 3, 2, 4),
        ]
    );
    assert_beam_invariants(&search, initial_bytes);

    // Also verify invariants frame-by-frame, including after frame 2's -inf
    // underflow and frame 3's pruning step where both nodes 2 and 3 must stay
    // distinct in the active set.
    search.clear();
    for (step, f) in frames.iter().enumerate() {
        search
            .update(Boundary::Carry, std::slice::from_ref(f))
            .unwrap();
        assert_beam_invariants(&search, initial_bytes);
        if step == 3 {
            let mut active = search.beam.as_ref().unwrap().active.clone();
            active.sort_unstable();
            assert_eq!(active, [2, 3]);
        }
    }
}

#[test]
fn beam_recovers_cleanly_when_all_active_nodes_underflow() {
    let terms = [vec![1, 2], vec![1, 3], vec![1, 2, 1], vec![1, 3, 2]];
    let frames = [
        // Frame 0: activate root child node 1 ([1]) at -1e308.
        Frame::new(0, vec![0.0, -1e308, -1.0, -1.0]).unwrap(),
        // Frame 1: depth-2 nodes 2 and 3 beat node 1 and fill the entire beam.
        Frame::new(1, vec![-1e308, -1.5e308, 0.0, 0.0]).unwrap(),
        // Frame 2: all currently active nodes (2 and 3) underflow to -inf;
        // only the fresh root child 1 remains finite.
        Frame::new(2, vec![-1e308, -1e308, -1e308, -1e308]).unwrap(),
        // Frames 3..=5: normal scores recover cleanly and complete all four terms.
        Frame::new(3, vec![-5.0, -1.0, -5.0, -5.0]).unwrap(),
        Frame::new(4, vec![-5.0, -5.0, -1.0, -0.5]).unwrap(),
        Frame::new(5, vec![-5.0, -1.0, -0.5, -5.0]).unwrap(),
    ];

    let mut search =
        Search::new(&terms, 4, 0, Algorithm::Beam(NonZeroUsize::new(2).unwrap())).unwrap();
    let initial_bytes = search.owned_bytes();

    for (step, f) in frames.iter().enumerate() {
        search
            .update(Boundary::Carry, std::slice::from_ref(f))
            .unwrap();
        assert_beam_invariants(&search, initial_bytes);
        if step == 1 {
            let mut active = search.beam.as_ref().unwrap().active.clone();
            active.sort_unstable();
            assert_eq!(active, [2, 3]);
        } else if step == 2 {
            assert_eq!(search.beam.as_ref().unwrap().active, [1]);
        }
    }

    assert_eq!(
        search.hits().collect::<Vec<_>>(),
        [
            hit(-2.0, 2, 3, 4),
            hit(-1.5, 2, 3, 4),
            hit(-3.0, 3, 3, 5),
            hit(-2.0, 3, 3, 5),
        ]
    );
}
