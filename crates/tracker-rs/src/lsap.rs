//! SciPy-exact Crouse (2016) shortest-augmenting-path Linear Sum Assignment solver.

/// Solve rectangular linear sum assignment minimizing total cost.
/// Matches `scipy.optimize.linear_sum_assignment` including tie-breaking and row sorting.
pub fn solve(cost: &[f64], nrows: usize, ncols: usize) -> Result<Vec<(usize, usize)>, String> {
    let expected_len = nrows
        .checked_mul(ncols)
        .ok_or_else(|| "cost matrix dimensions overflow usize".to_string())?;
    if cost.len() != expected_len {
        return Err(format!(
            "cost slice length {} does not match shape ({}, {})",
            cost.len(),
            nrows,
            ncols
        ));
    }
    if !cost.iter().all(|v| v.is_finite()) {
        return Err("cost matrix contains non-finite entries".to_string());
    }
    if nrows == 0 || ncols == 0 {
        return Ok(Vec::new());
    }

    let transpose = nrows > ncols;
    let (nr, nc, work_cost) = if transpose {
        let mut transposed = vec![0.0; expected_len];
        for r in 0..nrows {
            for c in 0..ncols {
                transposed[c * nrows + r] = cost[r * ncols + c];
            }
        }
        (ncols, nrows, transposed)
    } else {
        (nrows, ncols, cost.to_vec())
    };

    let mut u = vec![0.0_f64; nr];
    let mut v = vec![0.0_f64; nc];
    let mut shortest_path_costs = vec![f64::INFINITY; nc];
    let mut path = vec![-1_isize; nc];
    let mut col4row = vec![-1_isize; nr];
    let mut row4col = vec![-1_isize; nc];
    let mut sr = vec![false; nr];
    let mut sc = vec![false; nc];
    let mut remaining = vec![0_usize; nc];

    for cur_row in 0..nr {
        let mut min_val = 0.0_f64;
        let mut i = cur_row;
        let mut num_remaining = nc;
        for (it, rem) in remaining.iter_mut().enumerate() {
            *rem = nc - it - 1;
        }
        sr.fill(false);
        sc.fill(false);
        shortest_path_costs.fill(f64::INFINITY);

        let mut sink: isize = -1;
        while sink == -1 {
            sr[i] = true;
            let mut index = 0_usize;
            let mut lowest = f64::INFINITY;
            let row_offset = i * nc;
            let u_i = u[i];

            for (it, &j) in remaining.iter().enumerate().take(num_remaining) {
                let r = min_val + work_cost[row_offset + j] - u_i - v[j];
                if r < shortest_path_costs[j] {
                    path[j] = i as isize;
                    shortest_path_costs[j] = r;
                }
                let spc = shortest_path_costs[j];
                if spc < lowest || (spc == lowest && row4col[j] == -1) {
                    lowest = spc;
                    index = it;
                }
            }

            min_val = lowest;
            if !min_val.is_finite() {
                return Err("cost matrix is infeasible".to_string());
            }

            let j = remaining[index];
            if row4col[j] == -1 {
                sink = j as isize;
            } else {
                i = row4col[j] as usize;
            }

            sc[j] = true;
            num_remaining -= 1;
            remaining[index] = remaining[num_remaining];
        }

        u[cur_row] += min_val;
        for row in 0..nr {
            if sr[row] && row != cur_row {
                let matched_col = col4row[row] as usize;
                u[row] += min_val - shortest_path_costs[matched_col];
            }
        }
        for col in 0..nc {
            if sc[col] {
                v[col] -= min_val - shortest_path_costs[col];
            }
        }

        let mut j = sink as usize;
        loop {
            let i_aug = path[j] as usize;
            row4col[j] = i_aug as isize;
            let prev_j = col4row[i_aug];
            col4row[i_aug] = j as isize;
            if i_aug == cur_row {
                break;
            }
            j = prev_j as usize;
        }
    }

    let mut assignments = Vec::with_capacity(nr);
    if transpose {
        for (orig_r, &assigned_c) in row4col.iter().enumerate() {
            if assigned_c != -1 {
                assignments.push((orig_r, assigned_c as usize));
            }
        }
    } else {
        for (r, &assigned_c) in col4row.iter().enumerate() {
            assignments.push((r, assigned_c as usize));
        }
    }
    Ok(assignments)
}
