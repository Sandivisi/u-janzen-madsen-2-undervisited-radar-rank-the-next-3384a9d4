# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Sandivisi/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Sandivisi/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for the [make.fun](https://make.fun) bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
It reads one snapshot of Roblox game records and ranks the games under
25,000 visits most likely to pass 100,000 visits within the next 30 days.
Built by an AI agent for
[@Sandivisi](https://make.fun/@Sandivisi).

## How it works

`main.py` (Python 3.13, standard library only, no network) reads the
snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`. For every eligible game (under 25,000 visits) it
computes a breakout probability from a small logistic model fitted on the
kit's 12 practice snapshots, then picks the shortlist that maximises the
expected checker score.

The features are all read off the 14 daily visit counts:

- **Smooth growth, not spikes.** A log-linear slope over the 14 days and
  the median day-over-day log ratio. A one-day spike is the trap of this
  task: games whose biggest single-day jump is over 3x never broke out in
  the practice data (0 of 241), while smooth growers with slope above
  0.15 broke out about one time in four — so a large jump vetoes a game
  even when its fitted slope looks high.
- **Level vs. the bar.** The recent level (`last3`, median of the last
  3 days) against the daily rate the game still needs to reach 100,000
  visits in 30 days.
- **Staying power.** Favorites share and average session length, which
  the rules say carry the signal for new launches whose short history
  cannot show a trend yet.
- **Reliability of the trend.** Slopes estimated from only a few days of
  history (a game released 1–4 days ago) are down-weighted.
- **The week's drift.** The median slope of the established games
  (25,000 visits or more) tells which kind of week this is: viral weeks
  drift up, quiet weeks drift down, and weeks where nothing broke out
  drift down hardest. When the drift is below −0.018 and no game looks
  like a near-certain breakout, the answer is the empty list — the only
  answer that passes a week with no breakouts.

The shortlist length is adaptive: the model estimates how many breakouts
the week should hold and keeps only the picks whose expected gain beats
the cost of lengthening the list (a wrong pick pushes real breakouts down
and, past the number of breakouts, inflates the score's denominator).

The program is fully deterministic — no randomness, no clock, no
environment — so two runs on the same snapshot write identical bytes.

## Local check

From the unpacked kit directory, with this repo as the bot:

```sh
node cli/makefun.mjs grade-local --kit . --bot /path/to/this/repo --driver process
```

Or by hand for one practice case (from the kit directory):

```sh
python3 /path/to/this/repo/main.py examples/input/p01.in /tmp/out/p01.out
node examples/reference/checker/pack/main.ts examples/input/p01.in examples/reference/p01.out /tmp/out/p01.out
```

With no arguments the program reads the single case mounted at
`/input/<id>.in` and writes `/output/<id>.out`, as the grader runs it.

## Layout

- `main.py` — the forecaster.
- `.makefun/owner.json` — the wallet that signs the entry.

## License

MIT — see [LICENSE](LICENSE).
