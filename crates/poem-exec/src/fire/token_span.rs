use poem_ir::{ClassSet, RowAxis};

use super::compose::{MaskSpan, WindowTable};

/// The token rows a region's token-rowed values are cut by, in the run
/// `run` of the `runs` it is cut into: the run itself where the region runs
/// over tokens; where it runs over patches or voxels and reads token rows
/// beside them (an unpatchify), the token rows of its classes (`mask`, in
/// the fire's token `classes`), which start wherever those classes' tokens
/// do, not where their patches or voxels do. `None` where no one cut is
/// theirs: those token rows lie in more than one run, or the region is cut
/// into more than one run of its own axis, each of which would read only
/// its share of them.
#[must_use]
pub fn token_span(
    axis: RowAxis,
    run: MaskSpan,
    runs: usize,
    classes: &WindowTable,
    mask: &ClassSet,
) -> Option<MaskSpan> {
    match axis {
        RowAxis::Tokens => Some(run),
        RowAxis::Patches | RowAxis::Voxels if runs > 1 => None,
        RowAxis::Patches | RowAxis::Voxels => {
            classes.span(mask).map(Option::unwrap_or_default).ok()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fire::ClassWindow;

    fn rows(row_offset: u32, rows: u32) -> ClassWindow {
        ClassWindow {
            row_offset,
            rows,
            lane_offset: 0,
            lanes: 1,
        }
    }

    /// A picture's class behind a text class in token rows, and behind a
    /// reference picture's class in voxel rows.
    #[test]
    fn a_voxel_region_cuts_token_rows_where_its_classes_tokens_lie() {
        let tokens = WindowTable::new(vec![rows(0, 512), rows(512, 2880), rows(3392, 3072)]);
        let voxel_run = rows(12288, 11520);
        let picture = ClassSet::of([1]);
        let of = |axis, run, runs, mask| token_span(axis, run, runs, &tokens, mask);
        assert_eq!(
            of(RowAxis::Voxels, voxel_run, 1, &picture),
            Some(rows(512, 2880))
        );
        assert_eq!(
            of(RowAxis::Tokens, rows(512, 2880), 2, &picture),
            Some(rows(512, 2880))
        );
        // Classes 0 and 2 are apart in token rows: two runs, no one cut.
        let apart = ClassSet::of([0, 2]);
        assert_eq!(of(RowAxis::Voxels, voxel_run, 1, &apart), None);
        // One of two voxel runs would read only its share of the token rows.
        assert_eq!(of(RowAxis::Voxels, voxel_run, 2, &picture), None);
        // A class of no token rows reads none.
        let none = WindowTable::new(vec![rows(0, 0)]);
        assert_eq!(
            token_span(RowAxis::Voxels, voxel_run, 1, &none, &ClassSet::of([0])),
            Some(MaskSpan::default())
        );
    }
}
