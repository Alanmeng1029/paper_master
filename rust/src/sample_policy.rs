//! Sample eligibility on an unchanged single-stock observation clock.
//!
//! Callers must provide zero flags from the declared input RV definition.
//! These functions never delete observation rows or re-pair targets.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroPolicy {
    Retain,
    OriginAndTarget,
    HistoryAndTarget,
}

pub fn sample_mask(zero: &[bool], lookback: usize, policy: ZeroPolicy) -> anyhow::Result<Vec<bool>> {
    anyhow::ensure!(lookback > 0, "lookback must be positive");
    let mut prefix = Vec::with_capacity(zero.len() + 1);
    prefix.push(0usize);
    for &value in zero {
        prefix.push(prefix.last().copied().unwrap() + usize::from(value));
    }
    Ok((0..zero.len()).map(|origin| {
        if origin + 1 < lookback || origin + 1 >= zero.len() { return false; }
        match policy {
            ZeroPolicy::Retain => true,
            ZeroPolicy::OriginAndTarget => !zero[origin] && !zero[origin + 1],
            ZeroPolicy::HistoryAndTarget => {
                prefix[origin + 1] == prefix[origin + 1 - lookback] && !zero[origin + 1]
            }
        }
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_target_exclusion_does_not_bridge_the_removed_time() {
        let zero = [false, false, false, true, false, false];
        assert_eq!(sample_mask(&zero, 2, ZeroPolicy::OriginAndTarget).unwrap(),
                   vec![false, true, false, false, true, false]);
        // The valid original pair is 4 -> 5, never 2 -> 4.
    }

    #[test]
    fn history_exclusion_expires_at_the_exact_lookback_boundary() {
        let zero = [false, false, false, true, false, false, false, false];
        assert_eq!(sample_mask(&zero, 3, ZeroPolicy::HistoryAndTarget).unwrap(),
                   vec![false, false, false, false, false, false, true, false]);
    }

    #[test]
    fn final_target_and_stock_boundaries_are_never_invented() {
        for policy in [ZeroPolicy::Retain, ZeroPolicy::OriginAndTarget, ZeroPolicy::HistoryAndTarget] {
            assert_eq!(sample_mask(&[false; 3], 2, policy).unwrap(), vec![false,true,false]);
            assert!(sample_mask(&[], 2, policy).unwrap().is_empty());
            assert_eq!(sample_mask(&[false; 2], 4, policy).unwrap(), vec![false,false]);
        }
        assert!(sample_mask(&[false], 0, ZeroPolicy::Retain).is_err());
    }
}
