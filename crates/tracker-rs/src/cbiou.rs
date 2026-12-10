//! Overflow-safe symmetric Buffered IoU (C-BIoU), Size-Ratio Guard, and Hungarian matching.

use crate::lsap;

pub const DISALLOWED_COST: f64 = 1e6;
pub const MIN_RATIO_SIZE: f64 = 1e-3;
pub const LARGE_SIDE_THRESHOLD: f64 = 1e150;

#[inline]
fn box_iou_axes(
    ax1: f64,
    ay1: f64,
    ax2: f64,
    ay2: f64,
    bx1: f64,
    by1: f64,
    bx2: f64,
    by2: f64,
) -> f64 {
    let wa = (ax2 - ax1).max(0.0);
    let ha = (ay2 - ay1).max(0.0);
    let wb = (bx2 - bx1).max(0.0);
    let hb = (by2 - by1).max(0.0);
    let inter_w = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
    let inter_h = (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }
    let union = wa * ha + wb * hb - inter;
    if union <= 0.0 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

#[inline]
fn expand_box(b: [f64; 4], beta: f64) -> [f64; 4] {
    if beta <= 0.0 {
        return b;
    }
    let w = (b[2] - b[0]).max(0.0);
    let h = (b[3] - b[1]).max(0.0);
    let xc = b[0] + 0.5 * (b[2] - b[0]);
    let yc = b[1] + 0.5 * (b[3] - b[1]);
    let hw = 0.5 * w * (1.0 + beta);
    let hh = 0.5 * h * (1.0 + beta);
    [xc - hw, yc - hh, xc + hw, yc + hh]
}

#[inline]
pub fn box_iou_and_iomin(a: [f64; 4], b: [f64; 4]) -> (f64, f64) {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return (0.0, 0.0);
    }
    let area_a = ((a[2] - a[0]) * (a[3] - a[1])).max(1e-6);
    let area_b = ((b[2] - b[0]) * (b[3] - b[1])).max(1e-6);
    let union = (area_a + area_b - inter).max(1e-6);
    let min_area = area_a.min(area_b).max(1e-6);
    (inter / union, inter / min_area)
}

pub fn linear_match(
    boxes_a: &[[f64; 4]],
    boxes_b: &[[f64; 4]],
    beta_a: &[f64],
    beta_b: &[f64],
    min_biou: f64,
    size_ratio_max: Option<f64>,
    extra_disallow: Option<&[bool]>,
    extra_cost: Option<&[f64]>,
) -> Result<(Vec<(usize, usize)>, Vec<usize>, Vec<usize>), String> {
    let n = boxes_a.len();
    let m = boxes_b.len();
    if n == 0 || m == 0 {
        return Ok((Vec::new(), (0..n).collect(), (0..m).collect()));
    }

    let mut exp_a = Vec::with_capacity(n);
    for (b, &beta) in boxes_a.iter().zip(beta_a.iter()) {
        exp_a.push(expand_box(*b, beta));
    }
    let mut exp_b = Vec::with_capacity(m);
    for (b, &beta) in boxes_b.iter().zip(beta_b.iter()) {
        exp_b.push(expand_box(*b, beta));
    }

    let mut cost = vec![0.0_f64; n * m];
    let mut invalid = vec![false; n * m];
    let ratio_lim = size_ratio_max.filter(|&r| r > 0.0);

    for i in 0..n {
        let ba = boxes_a[i];
        let wa = (ba[2] - ba[0]).max(0.0).max(MIN_RATIO_SIZE);
        let ha = (ba[3] - ba[1]).max(0.0).max(MIN_RATIO_SIZE);
        let ea = exp_a[i];

        for j in 0..m {
            let idx = i * m + j;
            let bb = boxes_b[j];
            let wb = (bb[2] - bb[0]).max(0.0).max(MIN_RATIO_SIZE);
            let hb = (bb[3] - bb[1]).max(0.0).max(MIN_RATIO_SIZE);
            let eb = exp_b[j];

            let biou = box_iou_axes(ea[0], ea[1], ea[2], ea[3], eb[0], eb[1], eb[2], eb[3]);
            let mut rej = biou <= 0.0 || biou < min_biou;
            if !rej {
                if let Some(lim) = ratio_lim {
                    let wr = (wa / wb).max(wb / wa);
                    let hr = (ha / hb).max(hb / ha);
                    if wr > lim || hr > lim {
                        rej = true;
                    }
                }
            }
            if !rej {
                if let Some(mask) = extra_disallow {
                    if mask[idx] {
                        rej = true;
                    }
                }
            }
            invalid[idx] = rej;
            let add_c = extra_cost.map_or(0.0, |ec| ec[idx]);
            cost[idx] = if rej { DISALLOWED_COST } else { (1.0 - biou) + add_c };
        }
    }

    let assign = lsap::solve(&cost, n, m)?;
    let mut matched = Vec::with_capacity(assign.len());
    let mut matched_rows = vec![false; n];
    let mut matched_cols = vec![false; m];
    for (r, c) in assign {
        if !invalid[r * m + c] {
            matched.push((r, c));
            matched_rows[r] = true;
            matched_cols[c] = true;
        }
    }
    let unmatched_rows = (0..n).filter(|&i| !matched_rows[i]).collect();
    let unmatched_cols = (0..m).filter(|&j| !matched_cols[j]).collect();
    Ok((matched, unmatched_rows, unmatched_cols))
}
