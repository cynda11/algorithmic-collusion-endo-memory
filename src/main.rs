use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rayon::prelude::*;
use serde::Serialize;

// ============================================================
// Pricing and learning (memory 0..=5)
// ============================================================

#[inline]
fn state_index(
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
fn profit(prices: &[f64], i: u8, j: u8) -> f64 {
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
fn argmax(qrow: &[f64]) -> usize {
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
fn choose_action<R: Rng>(qrow: &[f64], tie_break_first: bool, rng: &mut R) -> usize {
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

#[derive(Clone, Copy, Debug)]
enum EpsMode {
    Decay,
    Constant,
    DecayFloor,
}

struct SelfPlayOutput {
    log_p1: Vec<u8>,
    log_p2: Vec<u8>,
    q1: Vec<f64>,
    q2: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn self_play_one<R: Rng>(
    rng: &mut R,
    t_steps: usize,
    prices: &[f64],
    alpha: f64,
    delta: f64,
    m1: u8,
    m2: u8,
    tie_break_first: bool,
    beta: f64,
    eps_mode: EpsMode,
    eps_param: f64,
) -> SelfPlayOutput {
    let n = prices.len();
    let n1 = n.pow(m1 as u32);
    let n2 = n.pow(m2 as u32);
    let mut q1 = vec![0.0f64; n1 * n];
    let mut q2 = vec![0.0f64; n2 * n];

    let mut p1 = rng.gen_range(0..n as u8);
    let mut p2 = rng.gen_range(0..n as u8);
    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (p2, p1, p2, p1, p2);

    let mut pend1: Option<(usize, u8, f64)> = None;
    let mut pend2: Option<(usize, u8, f64)> = None;

    let mut log_p1 = vec![0u8; t_steps];
    let mut log_p2 = vec![0u8; t_steps];

    let decay = if beta > 0.0 { (-beta).exp() } else { 1.0 };
    let mut eps = match eps_mode {
        EpsMode::Constant => eps_param,
        _ => 1.0,
    };
    let delta2 = delta * delta;

    for t in 0..t_steps {
        match eps_mode {
            EpsMode::Decay => eps *= decay,
            EpsMode::Constant => {}
            EpsMode::DecayFloor => eps = eps_param.max(eps * decay),
        }
        if t % 2 == 0 {
            let s1 = state_index(m1, h4, h3, h2, h1, h0, n);
            let a1 = if rng.gen::<f64>() < eps {
                rng.gen_range(0..n as u8)
            } else {
                choose_action(&q1[s1 * n..(s1 + 1) * n], tie_break_first, rng) as u8
            };
            let imm1 = profit(prices, a1, h4);
            pend1 = Some((s1, a1, imm1));
            h0 = h1;
            h1 = h2;
            h2 = h3;
            h3 = h4;
            h4 = a1;

            if let Some((s2, a2, imm2)) = pend2.take() {
                let ns2 = state_index(m2, h4, h3, h2, h1, h0, n);
                let bf2 = q2[ns2 * n..(ns2 + 1) * n]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let tgt2 = imm2 + delta * profit(prices, a2, a1) + delta2 * bf2;
                let idx = s2 * n + a2 as usize;
                q2[idx] = (1.0 - alpha) * q2[idx] + alpha * tgt2;
            }
            p1 = a1;
        } else {
            let s2 = state_index(m2, h4, h3, h2, h1, h0, n);
            let a2 = if rng.gen::<f64>() < eps {
                rng.gen_range(0..n as u8)
            } else {
                choose_action(&q2[s2 * n..(s2 + 1) * n], tie_break_first, rng) as u8
            };
            let imm2 = profit(prices, a2, h4);
            pend2 = Some((s2, a2, imm2));
            h0 = h1;
            h1 = h2;
            h2 = h3;
            h3 = h4;
            h4 = a2;

            if let Some((s1, a1, imm1)) = pend1.take() {
                let ns1 = state_index(m1, h4, h3, h2, h1, h0, n);
                let bf1 = q1[ns1 * n..(ns1 + 1) * n]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let tgt1 = imm1 + delta * profit(prices, a1, a2) + delta2 * bf1;
                let idx = s1 * n + a1 as usize;
                q1[idx] = (1.0 - alpha) * q1[idx] + alpha * tgt1;
            }
            p2 = a2;
        }
        log_p1[t] = p1;
        log_p2[t] = p2;
    }

    SelfPlayOutput {
        log_p1,
        log_p2,
        q1,
        q2,
    }
}

#[allow(clippy::too_many_arguments)]
fn q_star_from_frozen<R: Rng>(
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

// ============================================================
// Save Q tables (--save-q-dir)
// ============================================================

fn save_q_tables(
    qdir: &PathBuf,
    seed: u64,
    q1: &[f64],
    q2: &[f64],
    m1: u8,
    m2: u8,
    n: usize,
    k: u32,
) -> Result<()> {
    std::fs::create_dir_all(qdir)
        .with_context(|| format!("create_dir_all {}", qdir.display()))?;

    for (label, q, _m) in [("Q1", q1, m1), ("Q2", q2, m2)] {
        let path = qdir.join(format!("{}_seed_{}.csv", label, seed));
        let mut w = csv::Writer::from_path(&path)
            .with_context(|| format!("open {}", path.display()))?;
        let header: Vec<String> = (0..n).map(|j| format!("a{}", j)).collect();
        w.write_record(&header)?;
        let n_states = q.len() / n;
        for i in 0..n_states {
            let row: Vec<String> = (0..n)
                .map(|j| format!("{:.6}", q[i * n + j]))
                .collect();
            w.write_record(&row)?;
        }
        w.flush()?;
    }

    let meta = format!(
        "seed={}\n\
         m1={} m2={} k={} n_actions={}\n\
         state_encoding_P1 (m1={}): opp_last | own_last | opp_pen | own_pen | opp_antepen [first m1 slots]\n\
         state_encoding_P2 (m2={}): opp_last | own_last | opp_pen | own_pen | opp_antepen [first m2 slots]\n\
         state_idx formula: i = ((((opp_last*n + own_last)*n + opp_pen)*n + own_pen)*n + opp_antepen)\n\
           m=1: i = opp_last\n\
           m=2: i = opp_last*n + own_last\n\
           m=3: i = (opp_last*n + own_last)*n + opp_pen\n\
           m=4: i = ((opp_last*n + own_last)*n + opp_pen)*n + own_pen\n\
           m=5: i = ((((opp_last*n + own_last)*n + opp_pen)*n + own_pen)*n + opp_antepen)\n\
         action j = price j/k: 0=0.0000, 1={:.4}, 2={:.4}, 3={:.4}, 4={:.4}\n",
        seed, m1, m2, k, n,
        m1, m2,
        1.0 / k as f64, 2.0 / k as f64, 3.0 / k as f64, 4.0 / k as f64
    );
    std::fs::write(qdir.join(format!("meta_seed_{}.txt", seed)), meta)?;
    Ok(())
}

// ============================================================
// TAIL STATS
// ============================================================

struct TailStats {
    avg_price1: f64,
    avg_price2: f64,
    avg_profit1: f64,
    avg_profit2: f64,
    mode_pair: String,
    cycle_amp: f64,
    jump_count_large: i64,
}

fn compute_tail(prices: &[f64], log_p1: &[u8], log_p2: &[u8], tail: usize) -> TailStats {
    let t_steps = log_p1.len();
    let n = prices.len();
    let start = t_steps - tail;

    let mut ap1 = 0.0;
    let mut ap2 = 0.0;
    let mut apr1 = 0.0;
    let mut apr2 = 0.0;
    for i in start..t_steps {
        let i1 = log_p1[i];
        let i2 = log_p2[i];
        ap1 += prices[i1 as usize];
        ap2 += prices[i2 as usize];
        apr1 += profit(prices, i1, i2);
        apr2 += profit(prices, i2, i1);
    }
    let inv = 1.0 / tail as f64;
    ap1 *= inv; ap2 *= inv; apr1 *= inv; apr2 *= inv;

    let mut counts = vec![0u32; n * n];
    for i in start..t_steps {
        counts[(log_p1[i] as usize) * n + (log_p2[i] as usize)] += 1;
    }
    let mut best = 0usize;
    let mut best_c = counts[0];
    for i in 1..counts.len() {
        if counts[i] > best_c { best = i; best_c = counts[i]; }
    }
    let mode_pair = format!("({},{})", best / n, best % n);

    let tick = if n > 1 { prices[1] - prices[0] } else { 0.0 };
    let mut jump_count: i64 = 0;
    let mut prev_mkt =
        (prices[log_p1[start] as usize] + prices[log_p2[start] as usize]) * 0.5;
    let mut mkt_min = prev_mkt;
    let mut mkt_max = prev_mkt;
    for i in (start + 1)..t_steps {
        let cur = (prices[log_p1[i] as usize] + prices[log_p2[i] as usize]) * 0.5;
        if (cur - prev_mkt).abs() > tick + 1e-12 { jump_count += 1; }
        if cur < mkt_min { mkt_min = cur; }
        if cur > mkt_max { mkt_max = cur; }
        prev_mkt = cur;
    }

    TailStats {
        avg_price1: ap1, avg_price2: ap2, avg_profit1: apr1, avg_profit2: apr2,
        mode_pair, cycle_amp: mkt_max - mkt_min, jump_count_large: jump_count,
    }
}

// ============================================================
// CLI
// ============================================================

#[derive(Copy, Clone, Debug, ValueEnum)]
enum TieBreak { Random, First }

#[derive(Copy, Clone, Debug, ValueEnum)]
enum EpsCli { Decay, Constant, DecayFloor }

#[derive(Parser, Debug)]
#[command(about = "Self-play Q-learning + Klein optimality (fused, Rust port)")]
struct Args {
    #[arg(long, default_value_t = 1_000_000)] t: usize,
    #[arg(long, default_value_t = 6)] k: u32,
    #[arg(long)] n_actions: Option<u8>,
    #[arg(long, default_value_t = 0.3)] alpha: f64,
    #[arg(long)] beta: Option<f64>,
    #[arg(long, default_value_t = 0.95)] delta: f64,
    #[arg(long = "n_seeds", default_value_t = 100)] n_seeds: usize,
    #[arg(long = "seed_start", default_value_t = 1)] seed_start: u64,
    #[arg(long, default_value = "per_seed.csv")] csv: PathBuf,
    #[arg(long)] summary_csv: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = TieBreak::Random)] tie_break: TieBreak,
    #[arg(long, default_value_t = 3)] m1: u8,
    #[arg(long, default_value_t = 3)] m2: u8,
    #[arg(long, value_enum, default_value_t = EpsCli::Decay)] epsilon_mode: EpsCli,
    #[arg(long)] epsilon_value: Option<f64>,
    #[arg(long)] workers: Option<usize>,
    #[arg(long, default_value_t = 10_000)] tail: usize,
    #[arg(long)] t_conv: Option<usize>,
    #[arg(long)] beta_conv: Option<f64>,
    #[arg(long, default_value_t = 1e-4)] tol: f64,
    #[arg(long, default_value_t = 20_000)] window: usize,
    #[arg(long, default_value_t = 1e-4)] nash_tol: f64,
    /// Directory for terminal Q tables, one pair per seed.
    #[arg(long)] save_q_dir: Option<PathBuf>,
}

#[derive(Serialize, Debug)]
struct FusedRow {
    seed: u64, t: usize, k: u32, n_actions: u8, m1: u8, m2: u8,
    alpha: f64, beta: f64, delta: f64,
    epsilon_mode: String, epsilon_value: f64, tail: usize,
    avg_price1: f64, avg_price2: f64, avg_profit1: f64, avg_profit2: f64,
    mode_pair: String, cycle_amp: f64, jump_count_large: i64,
    s1_end: i64, a1_end: i64, s2_end: i64, a2_end: i64,
    q1_sa_actual: f64, q1_sa_greedy: f64, q1_star_best: f64,
    q2_sa_actual: f64, q2_sa_greedy: f64, q2_star_best: f64,
    gamma1_actual: f64, gamma1_greedy: f64,
    gamma2_actual: f64, gamma2_greedy: f64,
    is_nash_strict_actual: bool, is_nash_strict_greedy: bool, is_nash_lenient_greedy: bool,
    conv1_steps: i64, conv2_steps: i64, t_conv: i64,
}

fn main() -> Result<()> {
    let args = Args::parse();

    if args.t == 0 { bail!("--t must be positive"); }
    if args.k == 0 { bail!("--k must be positive"); }
    let n_actions = args.n_actions.unwrap_or((args.k + 1) as u8);
    if n_actions < 2 || n_actions as u32 > args.k + 1 {
        bail!("--n_actions must be in [2, k+1={}]", args.k + 1);
    }
    if n_actions > 128 { bail!("n_actions > 128 not supported (int8 logs)"); }
    if !(0..=5).contains(&args.m1) || !(0..=5).contains(&args.m2) {
        bail!("m1, m2 must be in 0..=5");
    }
    for m in [args.m1, args.m2] {
        let states = (n_actions as usize).checked_pow(m as u32)
            .context("state space overflow")?;
        let q_bytes = states.checked_mul(n_actions as usize)
            .and_then(|x| x.checked_mul(8))
            .context("Q table size overflow")?;
        let q_mb = q_bytes / (1024 * 1024);
        if q_mb > 1024 {
            bail!("Q table for m={} needs {} MB (too large, > 1 GB)", m, q_mb);
        }
    }
    let max_m = args.m1.max(args.m2) as usize;
    let min_t = (2 + max_m).max(6);
    if args.t < min_t {
        bail!("--t must be >= {} for m1={}, m2={}", min_t, args.m1, args.m2);
    }
    if args.tail == 0 || args.tail > args.t {
        bail!("--tail must be in [1, t]");
    }

    let beta_eff = args.beta.unwrap_or_else(|| (1_000_000f64).ln() / args.t as f64);
    if beta_eff < 0.0 { bail!("--beta must be >= 0"); }
    let t_conv = args.t_conv.unwrap_or(args.t);
    if t_conv == 0 { bail!("--t_conv must be positive"); }
    let beta_conv = args.beta_conv.unwrap_or_else(|| (1_000_000f64).ln() / t_conv as f64);
    if beta_conv < 0.0 { bail!("--beta_conv must be >= 0"); }
    if args.window == 0 { bail!("--window must be positive"); }

    let eps_mode = match args.epsilon_mode {
        EpsCli::Decay => EpsMode::Decay,
        EpsCli::Constant => EpsMode::Constant,
        EpsCli::DecayFloor => EpsMode::DecayFloor,
    };
    let eps_param = match args.epsilon_mode {
        EpsCli::Decay => 0.0,
        _ => args.epsilon_value.context("--epsilon_value required")?,
    };
    if eps_param < 0.0 { bail!("--epsilon_value must be >= 0"); }
    let tie_break_first = matches!(args.tie_break, TieBreak::First);

    if let Some(w) = args.workers {
        rayon::ThreadPoolBuilder::new().num_threads(w).build_global().ok();
    }

    let prices: Vec<f64> = (0..n_actions).map(|i| i as f64 / args.k as f64).collect();
    println!(
        "Scenario: m1={} v m2={} | tie_break={:?} | alpha={} delta={}",
        args.m1, args.m2, args.tie_break, args.alpha, args.delta
    );
    println!(
        "beta_train={:.4e} | beta_conv={:.4e} (t_conv={}) | n_actions={} | T={} | seeds={} | tail={} | save_q_dir={:?}",
        beta_eff, beta_conv, t_conv, n_actions, args.t, args.n_seeds, args.tail, args.save_q_dir
    );

    let seeds: Vec<u64> = (args.seed_start..args.seed_start + args.n_seeds as u64).collect();
    let done = AtomicUsize::new(0);
    let report_every = (args.n_seeds / 10).max(1);
    let eps_label = format!("{:?}", args.epsilon_mode).to_lowercase();
    let n_usize = n_actions as usize;
    let tail = args.tail;

    let rows: Vec<FusedRow> = seeds
        .par_iter()
        .filter_map(|&seed| {
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut rng = ChaCha12Rng::seed_from_u64(seed);
                let out = self_play_one(
                    &mut rng, args.t, &prices,
                    args.alpha, args.delta, args.m1, args.m2,
                    tie_break_first, beta_eff, eps_mode, eps_param,
                );
                let stats = compute_tail(&prices, &out.log_p1, &out.log_p2, tail);
                (out, stats)
            }));

            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            if d % report_every == 0 || d == args.n_seeds {
                eprintln!("progress {}/{}", d, args.n_seeds);
            }

            let (out, stats) = match run {
                Ok(x) => x,
                Err(e) => { eprintln!("ERR seed {}: {:?}", seed, e); return None; }
            };

            if let Some(qdir) = &args.save_q_dir {
                if let Err(e) = save_q_tables(
                    qdir, seed, &out.q1, &out.q2,
                    args.m1, args.m2, n_usize, args.k,
                ) {
                    eprintln!("WARN seed {}: save_q_tables failed: {}", seed, e);
                }
            }

            let t_orig = out.log_p1.len();
            let s1_end = state_index(
                args.m1,
                out.log_p2[t_orig - 3],
                out.log_p1[t_orig - 4],
                out.log_p2[t_orig - 5],
                out.log_p1[t_orig - 6],
                if t_orig >= 8 { out.log_p2[t_orig - 7] } else { 0 },
                n_usize,
            );
            let a1_end = out.log_p1[t_orig - 2];
            let s2_end = state_index(
                args.m2,
                out.log_p1[t_orig - 2],
                out.log_p2[t_orig - 3],
                out.log_p1[t_orig - 4],
                out.log_p2[t_orig - 5],
                if t_orig >= 7 { out.log_p1[t_orig - 6] } else { 0 },
                n_usize,
            );
            let a2_end = out.log_p2[t_orig - 1];

            let mut rng1 = ChaCha12Rng::seed_from_u64(seed.wrapping_mul(2));
            let mut rng2 = ChaCha12Rng::seed_from_u64(seed.wrapping_mul(2).wrapping_add(1));
            let (q1_star, conv1) = q_star_from_frozen(
                &mut rng1, &out.q2, args.m1, args.m2, &prices,
                t_conv, args.alpha, args.delta, beta_conv, args.tol, args.window,
            );
            let (q2_star, conv2) = q_star_from_frozen(
                &mut rng2, &out.q1, args.m2, args.m1, &prices,
                t_conv, args.alpha, args.delta, beta_conv, args.tol, args.window,
            );

            let q1_row = &out.q1[s1_end * n_usize..(s1_end + 1) * n_usize];
            let q1_star_row = &q1_star[s1_end * n_usize..(s1_end + 1) * n_usize];
            let q1_sa_actual = q1_row[a1_end as usize];
            let q1_sa_greedy = q1_row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let q1_star_best = q1_star_row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (g1_actual, g1_greedy) = if q1_star_best.abs() > 1e-12 {
                (q1_sa_actual / q1_star_best, q1_sa_greedy / q1_star_best)
            } else { (0.0, 0.0) };

            let q2_row = &out.q2[s2_end * n_usize..(s2_end + 1) * n_usize];
            let q2_star_row = &q2_star[s2_end * n_usize..(s2_end + 1) * n_usize];
            let q2_sa_actual = q2_row[a2_end as usize];
            let q2_sa_greedy = q2_row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let q2_star_best = q2_star_row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (g2_actual, g2_greedy) = if q2_star_best.abs() > 1e-12 {
                (q2_sa_actual / q2_star_best, q2_sa_greedy / q2_star_best)
            } else { (0.0, 0.0) };

            let (lo, hi) = (1.0 - args.nash_tol, 1.0 + args.nash_tol);
            Some(FusedRow {
                seed, t: args.t, k: args.k, n_actions,
                m1: args.m1, m2: args.m2,
                alpha: args.alpha, beta: beta_eff, delta: args.delta,
                epsilon_mode: eps_label.clone(), epsilon_value: eps_param, tail,
                avg_price1: stats.avg_price1, avg_price2: stats.avg_price2,
                avg_profit1: stats.avg_profit1, avg_profit2: stats.avg_profit2,
                mode_pair: stats.mode_pair, cycle_amp: stats.cycle_amp,
                jump_count_large: stats.jump_count_large,
                s1_end: s1_end as i64, a1_end: a1_end as i64,
                s2_end: s2_end as i64, a2_end: a2_end as i64,
                q1_sa_actual, q1_sa_greedy, q1_star_best,
                q2_sa_actual, q2_sa_greedy, q2_star_best,
                gamma1_actual: g1_actual, gamma1_greedy: g1_greedy,
                gamma2_actual: g2_actual, gamma2_greedy: g2_greedy,
                is_nash_strict_actual: g1_actual > lo && g1_actual < hi && g2_actual > lo && g2_actual < hi,
                is_nash_strict_greedy: g1_greedy > lo && g1_greedy < hi && g2_greedy > lo && g2_greedy < hi,
                is_nash_lenient_greedy: g1_greedy > lo && g2_greedy > lo,
                conv1_steps: conv1 as i64, conv2_steps: conv2 as i64, t_conv: t_conv as i64,
            })
        })
        .collect();

    let mut rows = rows;
    rows.sort_by_key(|r| r.seed);

    let mut w = csv::Writer::from_path(&args.csv)?;
    for r in &rows { w.serialize(r)?; }
    w.flush()?;
    println!("Saved: {}", args.csv.display());

    let summary_path = args.summary_csv.clone()
        .unwrap_or_else(|| args.csv.with_file_name("summary.csv"));
    write_summary(&summary_path, &rows, n_actions, &args, beta_eff, beta_conv, t_conv)?;
    println!("Saved: {}", summary_path.display());

    Ok(())
}

fn write_summary(
    path: &PathBuf,
    rows: &[FusedRow],
    n_actions: u8,
    args: &Args,
    beta_eff: f64,
    beta_conv: f64,
    t_conv: usize,
) -> Result<()> {
    if rows.is_empty() {
        eprintln!("warning: no successful seeds, summary.csv empty");
        return Ok(());
    }
    let n = rows.len() as f64;
    let mean = |f: &dyn Fn(&FusedRow) -> f64| rows.iter().map(f).sum::<f64>() / n;
    let frac = |f: &dyn Fn(&FusedRow) -> bool| rows.iter().filter(|r| f(r)).count() as f64 / n;

    let mut w = csv::Writer::from_path(path)?;
    let header: Vec<&str> = vec![
        "scenario","m1","m2","k","n_actions","alpha","beta_train","beta_conv",
        "t_train","t_conv","tail","n_seeds","n_errors",
        "mean_gamma1_actual","mean_gamma1_greedy","mean_gamma2_actual","mean_gamma2_greedy",
        "share_nash_strict_actual","share_nash_strict_greedy","share_nash_lenient_greedy",
        "n_gamma1_outliers_greedy","n_gamma2_outliers_greedy",
        "mean_conv1_steps","mean_conv2_steps","frac_conv1_hit_cap","frac_conv2_hit_cap",
        "mean_avg_price1","mean_avg_price2","mean_avg_profit1","mean_avg_profit2",
    ];
    w.write_record(&header)?;

    let scenario = format!("m1-{}_m2-{}", args.m1, args.m2);
    let row: Vec<String> = vec![
        scenario,
        args.m1.to_string(), args.m2.to_string(),
        args.k.to_string(), n_actions.to_string(),
        format!("{}", args.alpha),
        format!("{:.6e}", beta_eff), format!("{:.6e}", beta_conv),
        args.t.to_string(), t_conv.to_string(), args.tail.to_string(),
        rows.len().to_string(), (args.n_seeds - rows.len()).to_string(),
        format!("{:.6}", mean(&|r| r.gamma1_actual)),
        format!("{:.6}", mean(&|r| r.gamma1_greedy)),
        format!("{:.6}", mean(&|r| r.gamma2_actual)),
        format!("{:.6}", mean(&|r| r.gamma2_greedy)),
        format!("{:.6}", frac(&|r| r.is_nash_strict_actual)),
        format!("{:.6}", frac(&|r| r.is_nash_strict_greedy)),
        format!("{:.6}", frac(&|r| r.is_nash_lenient_greedy)),
        rows.iter().filter(|r| r.gamma1_greedy > 1.01).count().to_string(),
        rows.iter().filter(|r| r.gamma2_greedy > 1.01).count().to_string(),
        format!("{:.1}", mean(&|r| r.conv1_steps as f64)),
        format!("{:.1}", mean(&|r| r.conv2_steps as f64)),
        format!("{:.6}", frac(&|r| r.conv1_steps >= t_conv as i64)),
        format!("{:.6}", frac(&|r| r.conv2_steps >= t_conv as i64)),
        format!("{:.6}", mean(&|r| r.avg_price1)),
        format!("{:.6}", mean(&|r| r.avg_price2)),
        format!("{:.6}", mean(&|r| r.avg_profit1)),
        format!("{:.6}", mean(&|r| r.avg_profit2)),
    ];
    w.write_record(&row)?;
    w.flush()?;
    Ok(())
}