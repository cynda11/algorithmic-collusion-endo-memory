// Pricing and learning primitives from the main pricing runner.
use rand::Rng;

#[inline]
pub fn state_index(
    memory: u8,
    opp_last: u8,
    own_last: u8,
    opp_pen: u8,
    own_pen: u8,
    opp_antepen: u8,
    n: usize,
) -> usize {
    match memory {
        0 => 0,
        1 => opp_last as usize,
        2 => opp_last as usize * n + own_last as usize,
        3 => (opp_last as usize * n + own_last as usize) * n + opp_pen as usize,
        4 => {
            ((opp_last as usize * n + own_last as usize) * n + opp_pen as usize) * n
                + own_pen as usize
        }
        _ => {
            (((opp_last as usize * n + own_last as usize) * n + opp_pen as usize) * n
                + own_pen as usize)
                * n
                + opp_antepen as usize
        }
    }
}

#[inline]
pub fn profit(prices: &[f64], i: u8, j: u8) -> f64 {
    let pi = prices[i as usize];
    let pj = prices[j as usize];
    if pi < pj {
        pi * (1.0 - pi)
    } else if pi == pj {
        pi * 0.5 * (1.0 - pi)
    } else {
        0.0
    }
}

#[inline]
pub fn argmax(qrow: &[f64]) -> usize {
    let mut best = 0usize;
    let mut best_v = qrow[0];
    for (i, &v) in qrow.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

#[inline]
pub fn choose_action<R: Rng>(qrow: &[f64], tie_break_first: bool, rng: &mut R) -> usize {
    if tie_break_first {
        return argmax(qrow);
    }
    let mut max_val = qrow[0];
    for &v in &qrow[1..] {
        if v > max_val {
            max_val = v;
        }
    }
    let count = qrow.iter().filter(|&&v| v == max_val).count();
    if count == 1 {
        return argmax(qrow);
    }
    let target = rng.gen_range(0..count);
    let mut seen = 0usize;
    for (i, &v) in qrow.iter().enumerate() {
        if v == max_val {
            if seen == target {
                return i;
            }
            seen += 1;
        }
    }
    unreachable!("count > 1 guarantees a match")
}

#[allow(clippy::too_many_arguments)]
pub fn q_star_from_frozen<R: Rng>(
    rng: &mut R,
    q_opp: &[f64],
    m_learner: u8,
    m_opp: u8,
    prices: &[f64],
    t_conv: usize,
    alpha: f64,
    delta: f64,
    beta_conv: f64,
    tol: f64,
    window: usize,
) -> (Vec<f64>, usize) {
    let n = prices.len();
    let n_learner_states = n.pow(m_learner as u32);
    let mut q_star = vec![0.0f64; n_learner_states * n];

    let p_learner = rng.gen_range(0..n as u8);
    let p_opp = rng.gen_range(0..n as u8);
    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (p_opp, p_learner, p_opp, p_learner, p_opp);
    let mut pend: Option<(usize, u8, f64)> = None;

    let decay = if beta_conv > 0.0 {
        (-beta_conv).exp()
    } else {
        1.0
    };
    let mut eps = 1.0;
    let delta2 = delta * delta;

    let mut q_snapshot = q_star.clone();
    let mut steps_since_check = 0usize;
    let mut converged_at: i64 = -1;

    for t in 0..t_conv {
        if t % 2 == 0 {
            let s = state_index(m_learner, h4, h3, h2, h1, h0, n);
            let a = if rng.gen::<f64>() < eps {
                rng.gen_range(0..n as u8)
            } else {
                choose_action(&q_star[s * n..(s + 1) * n], false, rng) as u8
            };
            let imm = profit(prices, a, h4);
            pend = Some((s, a, imm));
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = a;
        } else {
            let s_opp = state_index(m_opp, h4, h3, h2, h1, h0, n);
            let a_opp = choose_action(&q_opp[s_opp * n..(s_opp + 1) * n], false, rng) as u8;
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = a_opp;

            if let Some((s, a, imm)) = pend.take() {
                let s_next = state_index(m_learner, h4, h3, h2, h1, h0, n);
                let best_future = q_star[s_next * n..(s_next + 1) * n]
                    .iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let target = imm + delta * profit(prices, a, a_opp) + delta2 * best_future;
                let idx = s * n + a as usize;
                q_star[idx] = (1.0 - alpha) * q_star[idx] + alpha * target;
            }
        }
        eps *= decay;
        steps_since_check += 1;
        if steps_since_check >= window {
            let diff = q_star.iter().zip(q_snapshot.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            if diff < tol {
                converged_at = t as i64;
                break;
            }
            q_snapshot.copy_from_slice(&q_star);
            steps_since_check = 0;
        }
    }

    if converged_at < 0 {
        converged_at = t_conv as i64;
    }
    (q_star, converged_at as usize)
}
