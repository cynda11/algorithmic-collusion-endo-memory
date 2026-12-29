mod kernel;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Parser;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::Serialize;

use kernel::{argmax, choose_action, profit, q_star_from_frozen, state_index};

const ACTIONS: usize = 5;
const GRID_K: u32 = 6;
const MONOPOLY: u8 = 3;
const ALPHA: f64 = 0.3;
const DELTA: f64 = 0.95;
const NASH_TOLERANCE: f64 = 1e-4;
const NASH_CHECK_WINDOW: usize = 20_000;

#[derive(Debug, Parser)]
#[command(about = "Sequential pricing experiment with a memory-one first mover")]
struct Args {
    #[arg(long)]
    seed: u64,
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=5))]
    m2: u8,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 100_000_000)]
    periods: usize,
    #[arg(long, default_value_t = 1_000_000)]
    checkpoint_every: usize,
    #[arg(long, default_value_t = 100_000)]
    tail: usize,
    #[arg(long, default_value_t = 1_000)]
    replay_steps: usize,
    #[arg(long, default_value_t = 100)]
    replay_tail: usize,
    /// Save both terminal self-play Q-tables with full floating-point precision.
    #[arg(long)]
    save_q: bool,
    /// Run the archived frozen-opponent Nash diagnostic at the end of self-play.
    #[arg(long)]
    final_nash: bool,
    #[arg(long, requires = "final_nash")]
    nash_periods: Option<usize>,
}

type PostedPrices = [u8; 2];

#[derive(Clone, Copy)]
struct Market {
    latest: [u8; 5],
    posted: PostedPrices,
}

impl Market {
    fn new(posted: PostedPrices) -> Self {
        let [first, second] = posted;
        Self {
            latest: [second, first, second, first, second],
            posted,
        }
    }

    fn state(&self, memory: u8) -> usize {
        let [h0, h1, h2, h3, h4] = self.latest;
        state_index(memory, h0, h1, h2, h3, h4, ACTIONS)
    }

    fn move_to(&mut self, firm: usize, action: u8) {
        let [h0, h1, h2, h3, _] = self.latest;
        self.latest = [action, h0, h1, h2, h3];
        self.posted[firm] = action;
    }
}

struct PriceWindow {
    prices: Vec<PostedPrices>,
    cursor: usize,
}

impl PriceWindow {
    fn new(size: usize) -> Self {
        Self {
            prices: vec![[0, 0]; size],
            cursor: 0,
        }
    }

    fn push(&mut self, posted: PostedPrices) {
        self.prices[self.cursor] = posted;
        self.cursor += 1;
        if self.cursor == self.prices.len() {
            self.cursor = 0;
        }
    }

    // Call once the full window has been filled. Preserve chronological sums.
    fn stats(&self, prices: &[f64]) -> WindowStats {
        let mut counts = [0usize; ACTIONS * ACTIONS];
        let mut totals = [0.0; 6];
        let mut previous: Option<f64> = None;
        let mut min_mean = f64::INFINITY;
        let mut max_mean = f64::NEG_INFINITY;
        let mut large_jumps = 0;
        for &[a, b] in self.prices[self.cursor..].iter().chain(&self.prices[..self.cursor]) {
            counts[a as usize * ACTIONS + b as usize] += 1;
            let (p1, p2) = (prices[a as usize], prices[b as usize]);
            let (mean_price, transaction_price) = ((p1 + p2) * 0.5, p1.min(p2));
            totals[0] += p1;
            totals[1] += p2;
            totals[2] += profit(prices, a, b);
            totals[3] += profit(prices, b, a);
            totals[4] += transaction_price;
            totals[5] += (1.0 - transaction_price).powi(2) * 0.5;
            if let Some(last) = previous {
                if (mean_price - last).abs() > prices[1] + 1e-12 {
                    large_jumps += 1;
                }
            }
            previous = Some(mean_price);
            min_mean = min_mean.min(mean_price);
            max_mean = max_mean.max(mean_price);
        }
        let mut mode = 0;
        for index in 1..counts.len() {
            if counts[index] > counts[mode] {
                mode = index;
            }
        }
        let inv = 1.0 / self.prices.len() as f64;
        let [avg_price1, avg_price2, avg_profit1, avg_profit2, avg_transaction_price,
             avg_consumer_surplus] = totals.map(|value| value * inv);
        WindowStats {
            avg_price1, avg_price2, avg_profit1, avg_profit2, avg_transaction_price,
            avg_consumer_surplus,
            mode_pair: format!("({},{})", mode / ACTIONS, mode % ACTIONS),
            cycle_amp: max_mean - min_mean,
            jump_count_large: large_jumps,
            actual_monopoly_share: counts[MONOPOLY as usize * (ACTIONS + 1)] as f64 * inv,
        }
    }
}

#[derive(Serialize)]
struct WindowStats {
    avg_price1: f64,
    avg_price2: f64,
    avg_profit1: f64,
    avg_profit2: f64,
    avg_transaction_price: f64,
    avg_consumer_surplus: f64,
    mode_pair: String,
    cycle_amp: f64,
    jump_count_large: usize,
    actual_monopoly_share: f64,
}

fn row(table: &[f64], state: usize) -> &[f64] {
    &table[state * ACTIONS..(state + 1) * ACTIONS]
}

struct ReplayStats {
    hit_period: Option<usize>,
    tail_share: f64,
    tie_seen: bool,
}

fn replay(
    initial: Market,
    first_firm: usize,
    tables: &[Vec<f64>; 2],
    memory: [u8; 2],
    steps: usize,
    tail: usize,
) -> ReplayStats {
    let focal = Market::new([MONOPOLY; 2]);
    let focal_absorbing = (0..2).all(|firm| {
        argmax(row(&tables[firm], focal.state(memory[firm]))) == MONOPOLY as usize
    });
    let max_memory = usize::from(memory[1]);
    let in_focal = |market: &Market| {
        focal_absorbing && market.posted == focal.posted
            && market.latest[..max_memory] == focal.latest[..max_memory]
    };

    let mut market = initial;
    let mut hit_period = in_focal(&market).then_some(0);
    let mut tail_count = 0;
    let mut tie_seen = false;
    for step in 0..steps {
        let firm = (first_firm + step) % 2;
        let values = row(&tables[firm], market.state(memory[firm]));
        let action = argmax(values);
        tie_seen |= values.iter().filter(|&&value| value == values[action]).count() > 1;
        market.move_to(firm, action as u8);
        if hit_period.is_none() && in_focal(&market) {
            hit_period = Some(step + 1);
        }
        if step >= steps - tail && market.posted == focal.posted {
            tail_count += 1;
        }
    }
    ReplayStats { hit_period, tail_share: tail_count as f64 / tail as f64, tie_seen }
}

#[derive(Serialize)]
struct Checkpoint {
    seed: u64,
    m1: u8,
    m2: u8,
    period: usize,
    epsilon: f64,
    p1_index: u8,
    p2_index: u8,
    h_latest: u8,
    h_previous: u8,
    h_previous2: u8,
    h_previous3: u8,
    h_previous4: u8,
    avg_price1: f64,
    avg_price2: f64,
    avg_profit1: f64,
    avg_profit2: f64,
    avg_transaction_price: f64,
    avg_consumer_surplus: f64,
    mode_pair: String,
    cycle_amp: f64,
    jump_count_large: usize,
    actual_monopoly_share: f64,
    replay_reaches_monopoly: bool,
    replay_monopoly_hit_period: Option<usize>,
    replay_monopoly_tail_share: f64,
    replay_tie_seen: bool,
    q1_a0: f64,
    q1_a1: f64,
    q1_a2: f64,
    q1_a3: f64,
    q1_a4: f64,
    q1_monopoly_gap: f64,
    q1_monopoly_is_greedy: bool,
    q1_monopoly_unique_best: bool,
}

fn checkpoint(
    args: &Args,
    period: usize,
    epsilon: f64,
    market: Market,
    tables: &[Vec<f64>; 2],
    stats: WindowStats,
) -> Checkpoint {
    let memory = [1, args.m2];
    let replay = replay(market, period % 2, tables, memory, args.replay_steps, args.replay_tail);
    let [q1_a0, q1_a1, q1_a2, q1_a3, q1_a4] =
        <[f64; ACTIONS]>::try_from(row(&tables[0], MONOPOLY as usize)).unwrap();
    let largest_alternative = q1_a0.max(q1_a1).max(q1_a2).max(q1_a4);
    let gap = q1_a3 - largest_alternative;
    let [h_latest, h_previous, h_previous2, h_previous3, h_previous4] = market.latest;
    Checkpoint {
        seed: args.seed, m1: 1, m2: args.m2, period, epsilon,
        p1_index: market.posted[0], p2_index: market.posted[1],
        h_latest, h_previous, h_previous2, h_previous3, h_previous4,
        avg_price1: stats.avg_price1, avg_price2: stats.avg_price2,
        avg_profit1: stats.avg_profit1, avg_profit2: stats.avg_profit2,
        avg_transaction_price: stats.avg_transaction_price,
        avg_consumer_surplus: stats.avg_consumer_surplus,
        mode_pair: stats.mode_pair, cycle_amp: stats.cycle_amp,
        jump_count_large: stats.jump_count_large, actual_monopoly_share: stats.actual_monopoly_share,
        replay_reaches_monopoly: replay.hit_period.is_some(),
        replay_monopoly_hit_period: replay.hit_period, replay_monopoly_tail_share: replay.tail_share,
        replay_tie_seen: replay.tie_seen, q1_a0, q1_a1, q1_a2, q1_a3, q1_a4,
        q1_monopoly_gap: gap, q1_monopoly_is_greedy: gap >= 0.0,
        q1_monopoly_unique_best: gap > 0.0,
    }
}

#[derive(Serialize)]
struct Nash {
    q1_sa_greedy: f64,
    q1_star_best: f64,
    q2_sa_greedy: f64,
    q2_star_best: f64,
    gamma1_greedy: f64,
    gamma2_greedy: f64,
    is_nash_strict_greedy: bool,
    conv1_steps: usize,
    conv2_steps: usize,
    t_conv: usize,
}

fn evaluate_nash(
    args: &Args,
    prices: &[f64],
    tables: &[Vec<f64>; 2],
    final_state: [usize; 2],
) -> Nash {
    let memory = [1, args.m2];
    let steps = args.nash_periods.unwrap_or(args.periods);
    let beta = (1_000_000f64).ln() / steps as f64;
    let mut learned = [0.0; 2];
    let mut best = [0.0; 2];
    let mut ratio = [0.0; 2];
    let mut convergence = [0; 2];
    for firm in 0..2 {
        let other = 1 - firm;
        let mut rng = ChaCha12Rng::seed_from_u64(args.seed.wrapping_mul(2).wrapping_add(firm as u64));
        let (q_star, period) = q_star_from_frozen(
            &mut rng, &tables[other], memory[firm], memory[other], prices, steps,
            ALPHA, DELTA, beta, NASH_TOLERANCE, NASH_CHECK_WINDOW,
        );
        let trained_row = row(&tables[firm], final_state[firm]);
        let star_row = row(&q_star, final_state[firm]);
        learned[firm] = trained_row[argmax(trained_row)];
        best[firm] = star_row[argmax(star_row)];
        if best[firm].abs() > 1e-12 {
            ratio[firm] = learned[firm] / best[firm];
        }
        convergence[firm] = period;
    }
    Nash {
        q1_sa_greedy: learned[0], q1_star_best: best[0],
        q2_sa_greedy: learned[1], q2_star_best: best[1],
        gamma1_greedy: ratio[0], gamma2_greedy: ratio[1],
        is_nash_strict_greedy: ratio.iter().all(|&x| x > 1.0 - NASH_TOLERANCE && x < 1.0 + NASH_TOLERANCE),
        conv1_steps: convergence[0], conv2_steps: convergence[1], t_conv: steps,
    }
}

#[derive(Serialize)]
struct TerminalRow {
    seed: u64,
    m1: u8,
    m2: u8,
    t: usize,
    tail: usize,
    beta: f64,
    avg_price1: f64,
    avg_price2: f64,
    avg_profit1: f64,
    avg_profit2: f64,
    avg_transaction_price: f64,
    avg_consumer_surplus: f64,
    mode_pair: String,
    cycle_amp: f64,
    jump_count_large: usize,
    actual_monopoly_share: f64,
    replay_reaches_monopoly: bool,
    q1_monopoly_gap: f64,
    s1_end: usize,
    a1_end: u8,
    s2_end: usize,
    a2_end: u8,
    q1_sa_greedy: Option<f64>,
    q1_star_best: Option<f64>,
    q2_sa_greedy: Option<f64>,
    q2_star_best: Option<f64>,
    gamma1_greedy: Option<f64>,
    gamma2_greedy: Option<f64>,
    is_nash_strict_greedy: Option<bool>,
    conv1_steps: Option<usize>,
    conv2_steps: Option<usize>,
    t_conv: Option<usize>,
    elapsed_seconds: f64,
}

fn save_tables(path: &Path, seed: u64, tables: &[Vec<f64>; 2]) -> Result<()> {
    for (firm, table) in tables.iter().enumerate() {
        let mut output = csv::Writer::from_path(path.join(format!("Q{}_seed_{seed}.csv", firm + 1)))?;
        output.write_record(["a0", "a1", "a2", "a3", "a4"])?;
        for values in table.chunks_exact(ACTIONS) {
            output.serialize(<[f64; ACTIONS]>::try_from(values).unwrap())?;
        }
        output.flush()?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.tail == 0 || args.tail > args.periods {
        bail!("--tail must be between 1 and --periods");
    }
    if args.checkpoint_every < args.tail {
        bail!("--checkpoint-every must be at least --tail");
    }
    if args.replay_tail == 0 || args.replay_tail > args.replay_steps {
        bail!("--replay-tail must be between 1 and --replay-steps");
    }
    if args.nash_periods == Some(0) {
        bail!("--nash-periods must be positive");
    }
    if args.periods < 2 {
        bail!("--periods must be at least 2");
    }
    fs::create_dir_all(&args.out)?;
    if fs::read_dir(&args.out)?.next().is_some() {
        bail!("output directory must be empty: {}", args.out.display());
    }

    let started = Instant::now();
    let prices: [f64; ACTIONS] = std::array::from_fn(|index| index as f64 / f64::from(GRID_K));
    let memory = [1, args.m2];
    let mut tables = memory.map(|m| vec![0.0; ACTIONS.pow(u32::from(m) + 1)]);
    let mut rng = ChaCha12Rng::seed_from_u64(args.seed);
    let mut market = Market::new([
        rng.gen_range(0..ACTIONS as u8),
        rng.gen_range(0..ACTIONS as u8),
    ]);
    let mut prices_window = PriceWindow::new(args.tail);
    let mut pending = [None; 2];
    let mut last_state = [0; 2];
    let beta = (1_000_000f64).ln() / args.periods as f64;
    let decay = (-beta).exp();
    let mut epsilon = 1.0;
    let delta_squared = DELTA * DELTA;
    let mut next_checkpoint = args.checkpoint_every.min(args.periods);
    let mut output = csv::Writer::from_path(args.out.join("checkpoints.csv"))?;
    let mut terminal = None;
    println!("seed={} m2={} training periods={}", args.seed, args.m2, args.periods);

    for period in 1..=args.periods {
        let firm = (period - 1) % 2;
        let other = 1 - firm;
        epsilon *= decay;
        let state = market.state(memory[firm]);
        let action = if rng.gen::<f64>() < epsilon {
            rng.gen_range(0..ACTIONS as u8)
        } else {
            choose_action(row(&tables[firm], state), false, &mut rng) as u8
        };
        last_state[firm] = state;
        let immediate = profit(&prices, action, market.latest[0]);
        pending[firm] = Some((state, action, immediate));
        market.move_to(firm, action);

        if let Some((old_state, old_action, first_profit)) = pending[other].take() {
            let next_state = market.state(memory[other]);
            let continuation = row(&tables[other], next_state).iter().copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let target = first_profit + DELTA * profit(&prices, old_action, action)
                + delta_squared * continuation;
            let entry = &mut tables[other][old_state * ACTIONS + usize::from(old_action)];
            *entry = (1.0 - ALPHA) * *entry + ALPHA * target;
        }

        prices_window.push(market.posted);
        if period == next_checkpoint {
            let point = checkpoint(&args, period, epsilon, market, &tables, prices_window.stats(&prices));
            output.serialize(&point)?;
            output.flush()?;
            println!("period={period} elapsed_seconds={:.2}", started.elapsed().as_secs_f64());
            if period == args.periods {
                terminal = Some(point);
            }
            next_checkpoint = period.saturating_add(args.checkpoint_every).min(args.periods);
        }
    }

    let endpoint = terminal.context("final checkpoint missing")?;
    if args.save_q {
        save_tables(&args.out, args.seed, &tables)?;
    }
    if args.final_nash {
        println!("Starting final frozen-opponent evaluation");
    }
    let nash = args.final_nash.then(|| evaluate_nash(&args, &prices, &tables, last_state));
    let mut per_seed = csv::Writer::from_path(args.out.join("per_seed.csv"))?;
    per_seed.serialize(TerminalRow {
        seed: args.seed, m1: 1, m2: args.m2, t: args.periods, tail: args.tail, beta,
        avg_price1: endpoint.avg_price1, avg_price2: endpoint.avg_price2,
        avg_profit1: endpoint.avg_profit1, avg_profit2: endpoint.avg_profit2,
        avg_transaction_price: endpoint.avg_transaction_price,
        avg_consumer_surplus: endpoint.avg_consumer_surplus,
        mode_pair: endpoint.mode_pair, cycle_amp: endpoint.cycle_amp,
        jump_count_large: endpoint.jump_count_large, actual_monopoly_share: endpoint.actual_monopoly_share,
        replay_reaches_monopoly: endpoint.replay_reaches_monopoly,
        q1_monopoly_gap: endpoint.q1_monopoly_gap,
        s1_end: last_state[0], a1_end: market.posted[0],
        s2_end: last_state[1], a2_end: market.posted[1],
        q1_sa_greedy: nash.as_ref().map(|n| n.q1_sa_greedy),
        q1_star_best: nash.as_ref().map(|n| n.q1_star_best),
        q2_sa_greedy: nash.as_ref().map(|n| n.q2_sa_greedy),
        q2_star_best: nash.as_ref().map(|n| n.q2_star_best),
        gamma1_greedy: nash.as_ref().map(|n| n.gamma1_greedy),
        gamma2_greedy: nash.as_ref().map(|n| n.gamma2_greedy),
        is_nash_strict_greedy: nash.as_ref().map(|n| n.is_nash_strict_greedy),
        conv1_steps: nash.as_ref().map(|n| n.conv1_steps),
        conv2_steps: nash.as_ref().map(|n| n.conv2_steps),
        t_conv: nash.as_ref().map(|n| n.t_conv),
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })?;
    per_seed.flush()?;
    println!("seed={} m2={} finished in {:.2}s", args.seed, args.m2, started.elapsed().as_secs_f64());
    Ok(())
}
