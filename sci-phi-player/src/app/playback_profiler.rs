//! Playback-loop diagnostics for the SensorPlane performance analysis.
//!
//! The `CameraTick` subscription emits a message every 16 ms. While
//! handling one message (playback staging + scene rebuild) takes longer
//! than that, messages queue up: the iced runtime drains all pending
//! messages with one `Application::update` call each and renders the
//! window only once per drain. Every drained message of one such "turn"
//! runs its own staging and `rebuild_scene()`, even though only the state
//! staged by the last one is ever drawn.
//!
//! This profiler makes that pipeline measurable with one summary log
//! line (INFO level, prefix `playback-stats:`) per reporting window:
//!
//! - `msgs=<n>/s` — processed CameraTick messages per second. At ~62/s
//!   the loop keeps up with the subscription period; values near the
//!   rendered-frame rate mean messages drain a growing backlog.
//! - `tick-gap` — wall time between consecutive tick-handling starts; a
//!   saturated loop tracks its full cycle cost here, not the 16 ms
//!   period.
//! - `stagings`, `steps avg` — staging calls per second and how many
//!   timesteps each advanced (the visible jump size per staged frame).
//! - `rebuild` — rate and cost of `rebuild_scene()` (the SensorPlane
//!   remesh).
//! - `redraws` — rendered frames per second, counted from
//!   `window::Event::RedrawRequested` via a shared atomic counter, so
//!   the probe itself adds no messages to the loop it measures.
//! - `msgs/redraw`, `msgs/rebuild` — the backlog factor B: CameraTick
//!   messages handled per rendered frame. A value of ~1 means no
//!   amplification.
//!
//! A summary is only logged for windows in which at least one staging
//! ran, so a paused application stays silent.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Shared counter of `window::Event::RedrawRequested` events.
///
/// Counting a redraw this way costs no message round-trip (an extra
/// message per redraw would perturb the very loop being measured).
pub type RedrawCounter = Arc<AtomicU64>;

/// Process-wide redraw counter.
///
/// `listen_raw` (which delivers `RedrawRequested`, unlike
/// `listen_with`, which filters it out) only accepts a non-capturing
/// `fn` pointer, so the redraw probe in the event listener cannot
/// borrow app state; it bumps this counter via
/// [`record_window_redraw`] instead. [`install_redraw_counter`] ties
/// the [`PlaybackProfiler`] to the same counter.
static WINDOW_REDRAWS: OnceLock<RedrawCounter> = OnceLock::new();

/// The process-wide redraw counter (created on first use).
///
/// Called once at application startup; the returned counter is handed
/// to [`PlaybackProfiler::new`] so the profiler reads the very counts
/// the probe produces.
pub fn install_redraw_counter() -> RedrawCounter {
    WINDOW_REDRAWS.get_or_init(RedrawCounter::default).clone()
}

/// Redraw probe for the (non-capturing) event listener.
///
/// Safe to call before [`install_redraw_counter`]; both lazily create
/// and then share the same counter, so no count is lost.
pub fn record_window_redraw() {
    WINDOW_REDRAWS
        .get_or_init(RedrawCounter::default)
        .fetch_add(1, Ordering::Relaxed);
}

/// Aggregated playback-loop numbers of one reporting window, ready for
/// logging and assertions.
pub struct WindowStats {
    pub messages_per_second: f64,
    pub tick_gap_avg_ms: f64,
    pub tick_gap_max_ms: f64,
    pub tick_handling_avg_ms: f64,
    pub stagings_per_second: f64,
    pub steps_per_staging_avg: f64,
    pub staging_avg_ms: f64,
    pub rebuilds_per_second: f64,
    pub rebuild_avg_ms: f64,
    pub rebuild_max_ms: f64,
    pub redraws_per_second: f64,
    pub messages_per_redraw: f64,
    pub messages_per_rebuild: f64,
}

/// Raw measurement sums of one reporting window, before rate/average
/// conversion.
#[derive(Default)]
struct Accumulation {
    ticks: u64,
    tick_gaps: u64,
    tick_gap_sum: Duration,
    tick_gap_max: Duration,
    tick_handling_sum: Duration,
    stagings: u64,
    staging_duration_sum: Duration,
    staging_steps_sum: u64,
    rebuilds: u64,
    rebuild_duration_sum: Duration,
    rebuild_duration_max: Duration,
    last_tick_start: Option<Instant>,
}

pub struct PlaybackProfiler {
    redraws: RedrawCounter,
    redraws_at_last_report: u64,
    report_interval: Duration,
    last_report_at: Instant,
    window: Accumulation,
}

impl PlaybackProfiler {
    pub fn new(redraws: RedrawCounter, report_interval: Duration, now: Instant) -> Self {
        // Baseline for the first reporting window: redraws that
        // happened before the profiler existed do not count.
        let redraws_at_last_report = redraws.load(Ordering::Relaxed);
        Self {
            redraws,
            redraws_at_last_report,
            report_interval,
            last_report_at: now,
            window: Accumulation::default(),
        }
    }

    /// Record the start of handling one CameraTick message.
    /// `now` is passed in so tests can drive the clock.
    pub fn record_tick(&mut self, now: Instant) {
        let acc = &mut self.window;
        if let Some(last) = acc.last_tick_start.replace(now) {
            let gap = now.saturating_duration_since(last);
            acc.tick_gaps += 1;
            acc.tick_gap_sum += gap;
            if gap > acc.tick_gap_max {
                acc.tick_gap_max = gap;
            }
        }
        acc.ticks += 1;
    }

    /// Record the total handling time of one CameraTick message.
    pub fn record_tick_handled(&mut self, handling: Duration) {
        self.window.tick_handling_sum += handling;
    }

    /// Record one `InstanceStore::stage_next` call: its total duration and
    /// the number of timesteps it advanced (the absolute difference of the
    /// staged timestep numbers; loop wraparounds distort that difference).
    pub fn record_staging(&mut self, duration: Duration, steps_taken: u64) {
        let acc = &mut self.window;
        acc.stagings += 1;
        acc.staging_duration_sum += duration;
        acc.staging_steps_sum += steps_taken;
    }

    /// Record one full `rebuild_scene()` execution.
    pub fn record_rebuild(&mut self, duration: Duration) {
        let acc = &mut self.window;
        acc.rebuilds += 1;
        acc.rebuild_duration_sum += duration;
        if duration > acc.rebuild_duration_max {
            acc.rebuild_duration_max = duration;
        }
    }

    /// When the reporting window is due, log a summary line and reset the
    /// accumulators. Returns the aggregated stats of the finished window
    /// (whether or not it was logged); `None` if the window was not due.
    ///
    /// Windows without any staging stay silent (paused playback must not
    /// spam the log), but their accumulators are reset either way.
    pub fn maybe_report(&mut self, now: Instant) -> Option<WindowStats> {
        let window_seconds = now
            .saturating_duration_since(self.last_report_at)
            .as_secs_f64();
        if window_seconds < self.report_interval.as_secs_f64() {
            return None;
        }

        let redraws_total = self.redraws.load(Ordering::Relaxed);
        let redraws = redraws_total.saturating_sub(self.redraws_at_last_report);
        self.redraws_at_last_report = redraws_total;

        let acc = std::mem::take(&mut self.window);
        let stats = WindowStats::from_accumulation(&acc, redraws, window_seconds);

        if acc.stagings > 0 {
            tracing::info!(
                "playback-stats: msgs={:.0}/s tick-gap avg={:.1} ms (max {:.1} ms) \
                 tick-handling avg={:.1} ms | stagings={:.0}/s steps avg={:.1} \
                 staging avg={:.2} ms | rebuilds={:.0}/s rebuild avg={:.1} ms \
                 (max {:.1} ms) | redraws={:.0}/s msgs/redraw={:.1} msgs/rebuild={:.1}",
                stats.messages_per_second,
                stats.tick_gap_avg_ms,
                stats.tick_gap_max_ms,
                stats.tick_handling_avg_ms,
                stats.stagings_per_second,
                stats.steps_per_staging_avg,
                stats.staging_avg_ms,
                stats.rebuilds_per_second,
                stats.rebuild_avg_ms,
                stats.rebuild_max_ms,
                stats.redraws_per_second,
                stats.messages_per_redraw,
                stats.messages_per_rebuild,
            );
        }

        self.last_report_at = now;
        Some(stats)
    }
}

impl WindowStats {
    fn from_accumulation(acc: &Accumulation, redraws: u64, window_seconds: f64) -> Self {
        let per_second = |count: u64| count as f64 / window_seconds.max(f64::EPSILON);
        let avg_ms = |sum: Duration, count: u64| {
            if count > 0 {
                sum.as_secs_f64() * 1000.0 / count as f64
            } else {
                0.0
            }
        };
        let per_unit = |numerator: u64, denominator: u64| {
            if denominator > 0 {
                numerator as f64 / denominator as f64
            } else {
                0.0
            }
        };
        Self {
            messages_per_second: per_second(acc.ticks),
            tick_gap_avg_ms: avg_ms(acc.tick_gap_sum, acc.tick_gaps),
            tick_gap_max_ms: acc.tick_gap_max.as_secs_f64() * 1000.0,
            tick_handling_avg_ms: avg_ms(acc.tick_handling_sum, acc.ticks),
            stagings_per_second: per_second(acc.stagings),
            steps_per_staging_avg: if acc.stagings > 0 {
                acc.staging_steps_sum as f64 / acc.stagings as f64
            } else {
                0.0
            },
            staging_avg_ms: avg_ms(acc.staging_duration_sum, acc.stagings),
            rebuilds_per_second: per_second(acc.rebuilds),
            rebuild_avg_ms: avg_ms(acc.rebuild_duration_sum, acc.rebuilds),
            rebuild_max_ms: acc.rebuild_duration_max.as_secs_f64() * 1000.0,
            redraws_per_second: per_second(redraws),
            messages_per_redraw: per_unit(acc.ticks, redraws),
            messages_per_rebuild: per_unit(acc.ticks, acc.rebuilds),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;

    fn is_close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() < 1e-9
    }

    #[test]
    fn report_is_due_only_after_the_interval_and_resets_the_window() {
        let counter = RedrawCounter::default();
        let base = Instant::now();
        let mut profiler = PlaybackProfiler::new(counter, Duration::from_millis(500), base);

        profiler.record_tick(base);
        profiler.record_tick(base + Duration::from_millis(20));
        profiler.record_tick_handled(Duration::from_millis(5));
        profiler.record_staging(Duration::from_millis(2), 10);
        profiler.record_rebuild(Duration::from_millis(12));

        // Window not due yet: nothing reported, accumulators untouched.
        assert!(
            profiler
                .maybe_report(base + Duration::from_millis(250))
                .is_none()
        );

        // Window due at +500 ms.
        let stats = profiler
            .maybe_report(base + Duration::from_millis(500))
            .expect("window should be due after the interval");
        // Two ticks in a 0.5 s window.
        assert!(is_close(stats.messages_per_second, 2.0 / 0.5));
        // One recorded gap of 20 ms.
        assert!(is_close(stats.tick_gap_avg_ms, 20.0));
        assert!(is_close(stats.tick_gap_max_ms, 20.0));
        // 5 ms handling spread over two ticks.
        assert!(is_close(stats.tick_handling_avg_ms, 2.5));
        assert!(is_close(stats.stagings_per_second, 1.0 / 0.5));
        assert!(is_close(stats.steps_per_staging_avg, 10.0));
        assert!(is_close(stats.staging_avg_ms, 2.0));
        assert!(is_close(stats.rebuilds_per_second, 1.0 / 0.5));
        assert!(is_close(stats.rebuild_avg_ms, 12.0));
        assert!(is_close(stats.rebuild_max_ms, 12.0));

        // After a report the accumulators reset: the next due window is
        // empty (and, having staged nothing, stays silent).
        let stats = profiler
            .maybe_report(base + Duration::from_millis(1010))
            .expect("window due again");
        assert!(is_close(stats.messages_per_second, 0.0));
        assert!(is_close(stats.tick_gap_avg_ms, 0.0));
        assert!(is_close(stats.steps_per_staging_avg, 0.0));
        assert!(is_close(stats.rebuild_avg_ms, 0.0));
    }

    #[test]
    fn redraw_ratios_only_count_events_since_the_last_report() {
        let counter = RedrawCounter::default();
        let base = Instant::now();

        // Redraws that predate the profiler (its baseline snapshot)
        // must not count for the first window.
        counter.store(10, Ordering::Relaxed);
        let mut profiler = PlaybackProfiler::new(counter.clone(), Duration::from_millis(100), base);

        profiler.record_tick(base);
        counter.fetch_add(10, Ordering::Relaxed); // during the first window
        profiler.record_staging(Duration::from_millis(1), 1);
        profiler.record_rebuild(Duration::from_millis(3));

        let stats = profiler
            .maybe_report(base + Duration::from_millis(110))
            .expect("window due");
        assert!(is_close(stats.redraws_per_second, 10.0 / 0.11));
        assert!(is_close(stats.messages_per_redraw, 1.0 / 10.0));
        assert!(is_close(stats.messages_per_rebuild, 1.0));
        assert!(is_close(stats.rebuild_avg_ms, 3.0));

        // The next window only counts redraws since the last report.
        counter.fetch_add(5, Ordering::Relaxed);
        profiler.record_tick(base + Duration::from_millis(300));
        profiler.record_staging(Duration::from_millis(1), 2);
        profiler.record_rebuild(Duration::from_millis(3));
        let stats = profiler
            .maybe_report(base + Duration::from_millis(420))
            .expect("window due");
        assert!(is_close(stats.redraws_per_second, 5.0 / 0.31));
        assert!(is_close(stats.messages_per_redraw, 1.0 / 5.0));
        assert!(is_close(stats.steps_per_staging_avg, 2.0));
    }
}
