"""Refuse to accept a pass that broke something, and hold it to a clock.

Two rules were being asked for in prose and ignored in practice.

BREAKAGE. "Never let a fix break something else" was an instruction, and an
instruction is a request. Between 2026-09-02 and 2026-09-03 17:00 the loop
landed 69 commits with no such rule in force, and the damage was exactly the
kind it describes: an exit that sized from a stored quantity instead of the
on-chain balance sold 40-60% of two positions, which booked losses the market
never produced, which demoted the only live strategy, which left every strategy
at live_approved=False so nothing could trade at all.

CLOCK. The sprint said "timeboxed" and named no time. A pass could spend an
hour understanding and still call itself compliant.

This makes both mechanical. It runs the tests that guard the money path and
compares the result to the snapshot taken before the pass started:

  * a test that PASSED before and FAILS now is a regression, and the pass is
    REJECTED regardless of what else it achieved;
  * a pass that ran past its budget without producing a settled swap is
    reported as OVER BUDGET, so the next pass inherits a shorter leash rather
    than the same open-ended one.

It cannot stop a bad commit from being written -- only the agent can do that
-- but it makes the breakage impossible to overlook, which is the part that
kept failing.

Usage:
    python scripts/pass_gate.py --snapshot   # before a pass
    python scripts/pass_gate.py --check      # after a pass
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "pass_gate_snapshot.json"

#: How long a pass may run before it is called over budget, when it has not
#: produced a settled swap. The user's target: a strategy adjusted or built to
#: reach live profitable trades inside ten minutes.
SPRINT_BUDGET_SEC = float(os.getenv("SPRINT_BUDGET_SEC", "600"))

#: The files that pin the money path. Kept narrow so the gate runs in seconds
#: and can be applied to every pass rather than skipped for being slow.
# Named explicitly rather than matched by keyword. A keyword sweep pulled in
# 47 files, some of which import TensorFlow and take minutes, so the gate could
# not finish and reported "0 passed" -- which would have waved every pass
# through. These are the files that pin the money path and run in seconds.
GATE_TESTS = (
    # Ladder step 1 must keep telling a DEAD HOST from a STARVED FEED. It
    # printed one verdict for both until p680, and that one string cost three
    # wrong readings in p679 alone. New test files do NOT join this list
    # automatically -- p680 shipped 8 tests the gate could not see.
    "test_the_ladder_says_process_down_not_feed_dead.py",
    # THE PRECEDENCE ORDER THAT DECIDES WHICH WALL A PASS WORKS.
    #
    # `classify_wall` names the ONE thing standing between the ledger and a
    # live-armed strategy, and every pass is steered by that header. Getting it
    # wrong is the most expensive mistake this loop has available: the previous
    # run spent 86 passes and 15 commits on the wrong wall for zero live trades.
    #
    # The property under guard is that a big POOLED book cannot claim the top of
    # the order on size alone. atf_static_scout reads 237 pooled trades against
    # 4 TRADEABLE ones and ZERO rows in trade_outcomes, so not one of this
    # repo's de-contamination instruments can see its record -- a book that
    # cannot be audited must not outrank one that can. That branch was ranked
    # onto tradeable trades for exactly this reason, and this file was RED for
    # several passes because the test still encoded the pooled behaviour it
    # replaced. Gating it stops the next reader "repairing" the correct code.
    "test_graduation_status_names_the_wall.py",
    # THE GATE MUST ASK THE MEASURED COST, NOT A STALE LITERAL.
    #
    # `symbol_edge_gate` bans a symbol once its book proves we lose money on it,
    # and the whole verdict turns on what a round trip is assumed to COST. The
    # literal 0.0065 stood in the source long after receipts said 0.4738%, and
    # at that gap a symbol returning +0.550% per trade -- which pays its own way
    # -- is banned for losing money. That is the gate refusing exactly the
    # evidence graduation is starved of, so a stale cost here reads as "no edge
    # anywhere" while the tape is fine.
    #
    # This file also pins that the cost is bound ONCE per verdict: asking the
    # accessor per clause lets a cache expiry land mid-decision and compare the
    # mean against one cost and the sign test against another -- two answers to
    # one question, from a function whose safety argument depends on the order
    # its two stages run in.
    "test_the_round_trip_cost_measured_its_own_default.py",
    # A GHOST-ONLY EXECUTOR MUST NOT OPEN THE LIVE GATE, AND THE SPLIT MUST
    # STILL LEAVE GRADUATION REACHABLE.
    #
    # 368 of atf_static's 376 closed trades were taken by a scout that
    # hardcodes wallet="ghost" and has no live branch at all, while the id
    # holding `live_approved` was the one that could not spend. Two executors
    # reporting into one ledger id is what produced 94 live-gate passes and
    # zero live trades. Both halves are gated: the scout id never approves
    # (a structural bar, not an artifact of today's symbol edge gate -- the
    # test pins `_live_tradeable` True so it cannot pass for the wrong
    # reason), and the signal id still CAN approve on its own record, so the
    # split earns graduation rather than making it unreachable.
    "test_scout_evidence_is_not_the_bots.py",
    # SETTLED BUYS THAT NEVER BECAME POSITIONS, AND THE CONTRACT AN EXIT AIMS AT.
    #
    # Every exit in this bot is driven off self.positions[symbol], so a settled
    # buy that leaves no row is never offered to the take-profit, the stop or
    # the timed exit -- 3.75 USDC of a 17.45 USDC book, 21% of it, was stranded
    # behind five settled swaps. The sibling file pins which CONTRACT the size
    # is read from: matching the settled row on trade_id broke on the SELL,
    # whose `buy` field is the QUOTE token, and booked 17.54249 CBETH at
    # 2861.26 -- a $50,193 position in a token the wallet holds zero of. Had an
    # exit fired on it, base_token_address (USDC) would have sized the sell
    # from the stable leg and sold the whole book.
    #
    # Both files were RED for several passes and neither was gated: 12 of the
    # suite's 22 invisible failures were here, all on one stale fixture that
    # omitted `purpose` from its settled rows, so the scan matched nothing and
    # adoption returned None before reading any balance at all.
    "test_an_unbooked_holding_is_adopted.py",
    "test_adoption_reads_the_token_it_bought.py",
    # THE OPERATOR'S NOTICES MUST NOT BE CUT SILENTLY.
    #
    # notify_sms did body[:300] and then printed "sent ... (300 chars)" as a
    # SUCCESS, so a notice that stopped mid-word was indistinguishable from a
    # whole one -- a 1,791-character notice went out as 300. The standing
    # orders describe those fragments and blame hand-abbreviation while
    # asserting the transport does not truncate; it did, so no amount of
    # writing full sentences could have fixed it. Gated because a silent slice
    # is trivially reinstated and impossible to notice from the send's output.
    "test_a_notice_is_segmented_not_truncated.py",
    # THE ONLY WALL CLOCK THE EXIT RULES HAVE, POOL-WIDE.
    #
    # Every exit rule in this bot is sample-driven, so a position whose feed
    # goes dark is unreachable by every rule that could end it. The dark-feed
    # sweeps are the answer and they fire on ANY symbol's tick by design --
    # which makes them the one clock that can reach such a position at all.
    #
    # That clock was sitting BELOW the window gate and the duplicate-tick
    # return in _handle_sample (fixed in edd0a88), so a bot added by
    # reconcile_pairs FOR A HELD SYMBOL had to fill a full 60-step window --
    # over an hour at CBBTC-USDC's measured 50 ticks/h -- before it would
    # sweep anything, while every dark position in the merged book waited.
    # Slots held by positions no rule can reach produce no closed round trip,
    # and closed TRADEABLE round trips are what graduation is gated on.
    "test_a_dark_symbols_position_is_still_closed_on_its_clock.py",
    # THE ONLY VIEW OF THE POSITIONS THAT BOOK NOTHING, AND IT COUNTS THEM.
    #
    # `hold_time_edge` is drawn from `trade_outcomes`, so it can only describe
    # round trips that BOOKED -- and the dark-feed sweep deliberately books
    # nothing, which makes the hold-time table a survivorship sample missing
    # exactly the longest-held positions. Measured 2026-09-10: 20 abandoned
    # positions against 67 booked round trips, so 23% of everything that ended
    # is invisible to the report this loop reasons about hold time with.
    #
    # The count has to be POSITIONS, not `trading_ops` rows. The sweep walks
    # the MERGED book of every bot, so N bots log the same drop, and a position
    # re-added from the persisted book is dropped again later -- CRV-USDC is 17
    # rows over 8.2 hours for one trade_id, and the live table is 90 rows for
    # 20 positions. A report counting rows would claim 4.5x the evidence loss
    # that happened, and this number is an argument ABOUT a guard that is
    # behaving correctly -- inflating it would argue for weakening it.
    "test_the_hold_time_report_counts_positions_not_log_rows.py",
    # THE SAME ROWS-ARE-NOT-EVENTS MISTAKE, ON THE ENTRY SIDE, AND IT SET A
    # SPRINT'S PRIORITY BEFORE IT WAS CAUGHT.
    #
    # [ed0d721e] was filed as "75% of the ghost lane's decision budget
    # re-decides one banned symbol", counted from `entry-predropped-edge-ban`
    # rows. Measured 2026-09-10, those 96 rows in one hour clustered to 25
    # ticks -- 23 clusters of EXACTLY FOUR rows at one instant, because four
    # `evaluate()` calls land on a tick and each logs its own drop. The symbol
    # took 34 of 259 decision cycles (13.1%) against 34 of 295 ticks (11.5%):
    # its fair share. The item was rejected on that arithmetic.
    #
    # The second half is the head series. `bot.py` seeds its prediction
    # summary with `direction_prob=0.5` and `net_margin=0.0` when the model
    # produced no reading, so counting those as readings lifts a collapsed
    # head's MAXIMUM back to exactly its ceiling -- and the maximum is what
    # decides whether `net_margin >= 0` was satisfiable at all. A census that
    # includes the sentinel reports the entry conjunct as reachable during the
    # ten hours its true maximum was negative on every symbol.
    "test_a_ban_row_count_is_not_a_decision_cycle_count.py",
    # STEP 8 OF THE PATH TO A PAID TRADE, AND IT WAS INVISIBLE HERE.
    #
    # This gate read 621 passed / 0 failed on 2026-09-10 while six tests in
    # this file were red -- what a live entry BOOKS: the receipt fill, the
    # recorded cost, that the swap spins once. They were red because the
    # symbol edge gate reads storage/trading_cache.db at test time, so
    # BASECAT-USDC crossing the ban threshold turned them red with no code
    # change at all. The fixture now pins that gate; the ban itself stands.
    # A gate that cannot see the money path is not a gate.
    "test_live_entry_books_the_receipt_fill.py",
    # THE CLIP AND THE PROFIT FLOOR, ALSO STEP 8, ALSO INVISIBLE.
    #
    # Four of its tests were red under a green gate. Two were the same
    # production-data leak as the file above; the other two asserted the flat
    # $0.02 SMALL_PROFIT_FLOOR that refused 385 of 385 ghost entries and was
    # deliberately replaced with a quarter of estimated cost. One of them was
    # literally named `..._reproduces_the_deadlock` -- a test demanding back
    # the gate that blocked everything. Inside the gate now so the next
    # rewrite of the floor cannot happen quietly.
    "test_live_clip_matches_the_plan.py",
    "test_demotion_needs_a_net_loss.py",
    # Upstream of every gate in this file. Both the re-arm rule and the
    # profitability floor read a LIFETIME live P/L that a demotion freezes, so
    # the only strategy with a live execution branch could never be re-armed
    # and was re-demoted within minutes of any hand reinstatement -- seven
    # demotions against one number. `approved_ids()` was empty all day on
    # 2026-09-06 and LIVE TRADES TODAY was 0. No guard below can matter while
    # nothing is permitted to trade at all.
    "test_a_demotion_is_not_a_life_sentence.py",
    "test_token_contract_guard.py",
    "test_ledger_rejects_artifacts.py",
    "test_dust_is_not_a_sparse_wallet.py",
    "test_atf_feed_corroboration.py",
    "test_feed_density_gate.py",
    "test_swap_never_requires_0x.py",
    "test_settled_swap_is_always_recorded.py",
    "test_token_resolution_unblocks_live.py",
    "test_money_path_records_tx_hash.py",
    "test_boundary_contracts.py",
    "test_phantom_position_never_blocks.py",
    # An entry that never resolves holds its symbol slot against every further
    # entry, which is how this pipeline goes dark for hours at a time. Both
    # halves of that are money path.
    "test_a_position_that_went_nowhere_still_exits.py",
    "test_a_symbol_must_be_able_to_pay_its_round_trip.py",
    # Base has no second route to fall through to, so one 429 on an allowance
    # read cancels the whole swap and the position stays held. Money path.
    "test_a_rate_limited_rpc_does_not_cancel_a_swap.py",
    # A forced close that sells half leaves the slot busy and the clock
    # running, so the same half-exit fires again on half the position.
    "test_a_forced_exit_is_not_downgraded_to_a_harvest.py",
    # The other half of that failure: an ordinary harvest sizing an exit to
    # 57% of a $1.50 clip leaves $0.65 of dust, which is below the notional
    # floor the ENTRY gate enforces and holds the symbol slot for an hour.
    "test_a_harvest_does_not_strand_a_position_we_would_refuse_to_open.py",
    # The guard that decides whether a stop can be enforced at all. It has
    # produced the two largest single losses in the book when it was wrong --
    # BSTONK -18.40% and BPAD -16.66%, the latter -$0.25493 in 34 minutes,
    # larger on its own than the entire live net. Money path by any reading,
    # and it was not in this list while it was failing.
    "test_a_stop_must_survive_one_tick.py",
    # The other half of the same money question: which symbols may be entered
    # at all. The ban list is what stops the book's proven destroyers from
    # being traded again, and its safety property -- that a symbol paid by
    # rare large wins is never mistaken for a loser -- protects AERO-USDC,
    # the largest positive line in the book (+1.97 over 38 round trips).
    "test_a_steady_loser_is_not_saved_by_its_variance.py",
    # ...and who is entering it. That ban list pooled every executor into one
    # verdict per symbol, so AERO-USDC read +1.805% over 46 round trips and
    # was ALLOWED while atf_static -- the only strategy with a live branch --
    # was -0.992% over its own 17 (t=-6.24). 26 of atf_static's 33 closed
    # round trips are on the two pairs this now refuses, carrying -0.502008
    # of realised loss, and 6 of the 9 rows in its re-arm window.
    "test_a_symbol_that_pays_for_one_executor_can_ruin_another.py",
    # What the entry gate believes a trade is worth before it spends the money.
    # It believed the strategy's own advertisement -- atf_static builds its
    # target as price*1.05, so the gate asked "is 5% more than the cost?" and
    # approved all 20 live entries ever taken. They delivered a median -0.25%
    # gross. Every one was sized below the $3.25 clip at which that strategy
    # breaks even, which is the whole of the -0.186371 book.
    "test_an_entry_is_credited_with_what_it_delivered.py",
    # The exit side of the same question. Every reversion exit passed the
    # distance between the price and its reference to the fee check as the
    # benefit of exiting. Measured over 2585 firings, that claim averages
    # +5.40% and delivers +0.16% at best against a 0.32% leg. It booked the
    # live AERO exit at 16:52 -- "harvesting 8.22%", realised -1.35% -- one of
    # the two trades that hold atf_static demoted off real money.
    "test_an_exit_is_credited_with_what_it_delivered.py",
    # Upstream of every other entry on this list. On 2026-09-06 the live
    # readiness check ran a full dataset rebuild synchronously on the asyncio
    # loop that polls prices, so the feed served 0 ticks across 32 symbols for
    # 26 minutes at a stretch, on a 900s timer. No guard below matters when no
    # price arrives to guard: a dark feed is indistinguishable from being
    # switched off, and it starves the ghost evidence that is the only way to
    # graduate a replacement for the demoted live strategy.
    "test_a_confusion_refresh_does_not_freeze_the_feed.py",
    # The scheduler returns ONE directive per tick and everything else is
    # discarded, so a candidate the entry gate provably refuses does not merely
    # fail -- it takes the tick away from the candidate behind it. Measured
    # 2026-09-07 over 238 decision cycles in 2h: 84 of the 153 enter directives
    # (54.9%) died at an edge gate whose verdict was available before the
    # directive was built, and 31 of the 33 emitted by `atf_static` -- the only
    # strategy with a live branch, and the one whose ghost round-trip rate is
    # the sole thing between here and a re-armed live lane -- were on a symbol
    # it is banned from.
    "test_a_banned_strategy_does_not_take_the_tick.py",
    # STEP 3 GHOST, AND IT WAS THE LANE'S BIGGEST BLIND SPOT. The scheduler's
    # `no_candidates` branch terminated 1083 of 1646 route evaluations in 6h on
    # 2026-09-10 and wrote NO trading_ops row at all, so three passes of funnel
    # census attributed the missing candidates to the symbol edge ban -- a gate
    # that had refused the worst-affected symbol (DRB-USDC: 34 quote-OK
    # candidates, zero other rows) exactly zero times.
    "test_a_quote_ok_candidate_leaves_a_reason.py",
    # The census that reads the four entry conjuncts, which is how the closed
    # lane was found: two of them (direction_prob, and confidence via
    # exit_conf) were satisfied 0 times in 2000 snapshots over 24h against
    # their 0.6 floors. The tests pin the ways that instrument could lie --
    # chiefly that an UNMEASURED conjunct must not read as a failing one, and
    # that a conjunct is read from the payload key its consumer binds rather
    # than from its own name.
    "test_entry_conjunct_census_names_the_binding_floor.py",
    # Half the book was decided by the fee rather than by the market. Measured
    # 2026-09-07 over the 117 closed round trips of the last 7 days on symbols
    # the live lane could actually have traded -- the same population
    # graduation scores -- 58 of them (49.6%) closed on a move smaller than the
    # fee they paid: -0.003928 of gross BETWEEN THEM against 0.745317 in fees.
    # The book is -0.234002 with them and +0.515244 without. `confidence_drop`
    # and `negative_margin` fire at MIN_HOLD_SECONDS (300s) and asked nothing
    # about cost, pre-empting `timed-exit` -- which does ask -- by ten minutes.
    # The guard tests here are the load-bearing half: the stop must still
    # outrank the deferral and the stale clock must still release an in-band
    # position, or a bearish model pins it open forever.
    "test_an_opinion_cannot_spend_a_round_trip_the_move_never_earned.py",
    # The supply side of every number above. `_fetch_rest_price` learned to
    # tell a slow endpoint from a stall in our own loop, and then the poll
    # discarded the tick anyway -- its own comment said the endpoint "was
    # never really asked" and nothing asked it. Measured 2026-09-07 over the
    # 6h to 05:13 of one production log: 1185 ticks published, 1251 dropped,
    # 1230 REST timeouts our own loop caused, and 7 upstream HTTP 429s. The
    # feed was losing 51% of its ticks to this process, not to the network.
    # At 265 ticks/h across 12 symbols nothing can be traded on the minutes
    # timescale this loop targets, no stop can bind, and the ghost round trips
    # that re-arm a demoted strategy accrue too slowly to reach the bar.
    "test_a_stalled_batch_is_re_asked_not_discarded.py",
    # A bot slot IS the decision cycle -- every entry rule, every exit rule and
    # every ghost round trip hangs off TradingBot._handle_sample, and only a bot
    # calls it. The pool handed those slots out on volume and volatility alone.
    # Measured 2026-09-07 over 6h: 379 of 596 decision cycles (63.6%) landed on
    # a symbol carrying a SYMBOL-level standing refusal, so no strategy could
    # have entered any of them. Against the live select_pairs ranking, 5 of the
    # top 18 slots were COMP/CLANKER/JITOSOL/CBBTC/PEPE. The second file pins
    # the eviction half: a held position must keep its bot however its symbol
    # is judged, because that bot is the only thing that can sell it.
    "test_a_bot_slot_is_not_spent_on_a_symbol_nothing_may_enter.py",
    "test_a_held_position_is_never_evicted.py",
    # What the evidence a licence rests on is allowed to be. Measured
    # 2026-09-07, replaying the 30-day ghost book at the $6 live clip through
    # services/roundtrip_cost and splitting on ledger._live_tradeable: 312
    # live-tradeable round trips net +7.157, of which the 20 held longer than
    # 4h contribute +7.938 and the 292 held inside 4h net -0.779. atf_static,
    # the only live-capable strategy, reads +1.0596 over 181 tradeable trades
    # with all holds and -0.9080 over 175 inside 4h -- six rows flip its sign.
    # The worst is CBBTC-USDC +22.20% held 30,617 minutes (21.3 days) against
    # MAX_HOLD_SECONDS of 3600; that one row IS atf_static/CBBTC's whole
    # +0.6705 and made it the top-ranked tradeable pair in the system.
    # `_is_implausible` bounds an outcome in DOLLARS and could not see any of
    # it: $1.31 at the $6 clip passes the $2.00 cap. The bound had to be in
    # TIME. Both production writers now hand the ledger a holding period, and
    # the call-site assertions here are the load-bearing half -- a guard the
    # exit paths do not feed fails open on 100% of the book.
    "test_a_three_week_hold_is_not_minutes_scale_evidence.py",
    # ...and HOW MUCH of that evidence the gate can actually see. The
    # `ghost.tradeable` sub-counter the graduation and re-arm bars read is only
    # maintained forward by `record()`, so when it landed it started every
    # strategy at zero. Measured 4.7h later: 394 ghost trades in the ledger
    # against SEVEN in the tradeable counters, 33 of 37 entries with no
    # `tradeable` key at all, and atf_static -- the only executor with a live
    # branch -- judged on 1 round trip while its recorded history held 174
    # live-tradeable in-horizon ones at a 44.8% win rate. Those two samples give
    # opposite instructions: 1-of-20 says collect more evidence, 78/174 against
    # a 55% bar says there is no edge to find. This guards the reconstruction
    # that tells them apart, including that it applies the LEDGER'S predicates
    # rather than a second copy of them, and that `reconcile_window` refuses to
    # locate a rolling window it cannot prove -- which it cannot for both
    # live-relevant strategies.
    "test_graduation_reads_one_trade_of_a_174_trade_record.py",
    # THE TWO FILES THAT PIN GRADUATION ITSELF, AND THEY WERE NOT IN THIS LIST.
    #
    # Everything above guards a rule ABOUT promotion. These two are the rule:
    # test_strategy_ledger.py owns graduate/demote/re-arm and the tradeable
    # sub-book the bar reads; test_readiness_report.py owns
    # live_readiness_report and _build_transition_plan, which decide whether
    # live is armed at all and publish halt_live.
    #
    # Measured 2026-09-07 07:24 at c8537d1: this gate reported 346 passed / 0
    # failed while SEVEN tests in these two files were red on main, and had
    # been since dcb7517 at 02:03 changed the promotion rule without updating
    # its own tests. Five passes were signed off by a green gate in that
    # window. One of the seven was a real defect -- an AttributeError on
    # `_last_confusion_refresh` that takes the entire live-readiness report
    # down -- and nothing outside those files could see it.
    #
    # A gate that cannot see the promotion tests is not a gate. Both files run
    # in ~12s combined, so the "kept narrow so it runs in seconds" rule above
    # is not strained by including them.
    "test_strategy_ledger.py",
    "test_readiness_report.py",
    # ...and the file that pins the two to EACH OTHER. The gate above owns the
    # rule; this owns the invariant that the REPORT measures the same thing the
    # rule does. Measured 2026-09-10: scripts/readiness_report.collect computed
    # `ready` from the pooled ghost book while _evaluate_graduation_locked
    # judges _tradeable_of(ghost) and returns early on graduation_blocked /
    # GHOST_ONLY_STRATEGY_IDS / demote_reason. atf_static read 52 trades
    # +1.5407 pooled and 4 trades -0.0187 tradeable; atf_static_scout read 236
    # +6.4818 pooled and 3 -0.0778 tradeable and is permanently ghost-only.
    # Both were reported ready, both already carried graduated_ts, and the wall
    # printed at the top of every pass therefore read "READY BUT UNSTAMPED --
    # the ledger is not stamping graduated_ts" while the stamps existed and the
    # gate was correctly refusing them. Passes were aimed at the stamping code,
    # which was not broken. Both files could be green while disagreeing about
    # every strategy in the ledger, so neither could catch it alone.
    "test_readiness_is_not_computed_from_the_pooled_ghost_book.py",
    # The per-symbol edge table that answers "is there a symbol we can spend on
    # where the edge survives the fee". It is a measurement, not a gate, but a
    # measurement the next pass will BUILD A STRATEGY FROM, so its arithmetic
    # is on the money path. All three of its mistakes have shipped here: a
    # refused symbol carrying the tradeable total, an annulled reversal summed
    # as a fill, and a cost rate subtracted from a dollar amount instead of
    # charged against notional. Verified by mutation -- each of the three
    # reintroduced separately turns this file red.
    "test_a_refused_symbol_cannot_carry_the_tradeable_book.py",
    # The same split measured from the OTHER source, plus the arithmetic that
    # says whether the spendable book is losing on direction or on cost. The
    # entry above reads the ledger; this reads trade_outcomes, so the two can
    # disagree and a disagreement is the signal. Measured 2026-09-10 over 7
    # days: POOLED 124 trips +0.7915 against LIVE-TRADEABLE 109 trips -0.7877,
    # with 12% of the volume supplying 100% of the positive sign (BSTONK alone
    # +1.7017). Splitting that further, gross +0.6289 against fees 1.4166 --
    # a real +0.2625%-of-notional edge handed to a 0.5913% cost, so it is a
    # cost problem and not a direction problem, and the two have opposite
    # fixes. The tests pin the units (clip is notional PER ROUND TRIP, and a
    # rate-versus-dollar slip here would misprice every point on the clip
    # curve) and BOTH sides of the floor rule: an edge below the variable
    # 0.3187% loses even at a $1,000,000 clip, and an edge above it loses at
    # $2 and wins at $20. Four of its first six go red if the tradeability
    # predicate is forced to "everything is tradeable", which is the pooled
    # reading wearing the right label.
    "test_the_pooled_ghost_book_is_not_the_graduation_book.py",
    # The symbol-admission rule the two entries above point at, and the shape
    # both of its earlier stages miss. AERO-USDC is 36 of the 109 live-
    # tradeable round trips in 7 days -- a THIRD of the spendable evidence
    # budget -- at t=-1.44 and sign p=0.632, both comfortably inside their
    # thresholds, while its summed gross is 0.4676 short of what those trips
    # cost. "Wins small and often, loses big and rarely" defeats a statistic
    # that divides by dispersion and one that counts how OFTEN cost is
    # cleared. The fixture is the real 36-row book because no synthetic one
    # separates the three tests. Also pins the two properties that keep the
    # rule from being a knob: MIN_SAMPLES is DERIVED from the confidence
    # (smallest n with 0.5**n < SIGN_MAX_P, so 1-3 trip buckets can never be
    # judged), and the new stage sits behind `mean >= cost` so it can no more
    # overturn a positive mean than the sign test can -- a rare-large-WINS
    # payoff must survive it. Verified by mutation: SYMBOL_EDGE_TOTAL_MAX_P
    # driven to zero turns the AERO case red with the right message.
    "test_a_symbol_that_loses_in_rare_lumps_is_refused.py",
    # JET'S 274ea86 APPLIED TO MY OWN NUMBER, and it was carrying it too. The
    # admission rule above takes the live-tradeable book to +0.4711% of
    # notional, above the 0.3187% variable floor -- and 103% of that edge is
    # ONE UNI-USDC round trip at +122.89% on a $0.59 notional. Without it the
    # same book is -0.0119%. A rule with a derived minimum sample cannot judge
    # a one-trip symbol, correctly; the bug is the REPORT claiming an edge on
    # its behalf and then offering a clip curve, which is expensive advice to
    # take from one row. Third occurrence of this shape here (AERO's +161%
    # repricing row, BSTONK's 12%-of-volume/100%-of-sign, this), so the
    # leave-one-out now prints beside every edge the script reports.
    "test_an_edge_carried_by_one_row_is_not_reported_as_an_edge.py",
    # THE ROOT CAUSE OF THE TWO ENTRIES ABOVE. take_profit_limit and
    # target_hit both fire on price >= target_price and the GHOST exit booked
    # the tick that crossed the target, not the target -- crediting the
    # position with the whole gap between two samples. 7 of the 14 TP exits in
    # 7 days booked above 1.10x their target and those SEVEN ROWS are +2.2905
    # of the ghost book's +2.3461 of gross; the other 117 trips carry +0.0556.
    # The live-tradeable book without them is 106 trips at -0.3225, NEGATIVE.
    # The LIVE path has had a fill-plausibility guard since the entry fix and
    # the ghost path had none, so the ghost book recorded fills the live lane
    # rejects on sight -- and the ghost book is what earns a live licence.
    # Both directions are pinned: a limit exit cannot book past its limit plus
    # one leg's fee, and a stop/timed/model exit is NOT clamped to a target
    # that was never reached, which would book a profit that did not happen.
    "test_a_ghost_take_profit_cannot_fill_past_its_own_limit.py",
    # The WIRING of that clamp, which the test above cannot see. It calls
    # `limit_exit_fill_price` directly, so it passed while the seam broke:
    # the ghost booking branch took `gross_profit = (price - entry) * size`
    # from the RAW tick while reporting the CLAMPED price as the row's
    # exit_price. The clamp never reached the P/L -- and because
    # `validate_outcome_math` cross-checks (exit_price - entry) * qty against
    # gross_profit to 1e-8, the two disagreed BY CONSTRUCTION on every
    # overshoot, returning gross_profit_mismatch and dropping the exit into
    # `hold-accounting-invalid`. THE POSITION NEVER CLOSES. 12 of 14 TP exits
    # overshoot, so this would have refused nearly every profitable ghost exit
    # the moment production reloaded -- arriving from the commit whose message
    # says it fixed the book. A function verified in isolation proves the
    # function and not the wiring; this file tests the composition.
    "test_a_clamped_limit_exit_books_the_clamped_gross.py",
    # The same class again, in the tool that NAMES THE WALL. tradeable_book
    # had `clamped_gross` and IMPLAUSIBLE_RET and used them only in
    # `symbol_edge`, while the headline direction-or-cost verdict read the RAW
    # gross -- printing "a POSITIVE gross edge means this is a cost problem"
    # off +0.2625% that is TWO overshoot rows. De-contaminated the same book
    # is -0.3292%: DIRECTION, not cost, and two passes of cost-model work were
    # aimed at the wrong one. Arithmetic that exists but is not wired into the
    # number people read is the same defect as arithmetic that is wrong.
    "test_the_direction_or_cost_verdict_ignores_contaminated_rows.py",
    # The gate that was refusing 100% of entries, and the half of its tests
    # that matters. `_tick_jumps` read prices without timestamps, so a 40%
    # move across a 31-hour hole in the feed scored as a single-tick jump and
    # every symbol dense enough to judge was banned. The three tests here that
    # PASS both before and after the fix are the load-bearing ones: they prove
    # a 40% move between two ticks one second apart, MOONBASE's denomination
    # flip, and a calm dense AERO feed all still get the verdict they had.
    "test_a_stop_gate_cannot_call_a_31_hour_gap_one_tick.py",
    # A brain that cannot answer, reaching the money path as "no opinion".
    # `trading.brain_bridge` returns (None, 0.0) for a refused connection, a
    # timeout, a bad body AND for a genuine abstention, and both callers --
    # `trading/bot.py:5014` and `services/ga_service.py:296` -- document that
    # as "the caller already treats a None answer as no opinion".
    #
    # Measured 2026-09-07 08:35 on the node BRAIN_ENDPOINT defaults to: :8090
    # served /health (uptime 32.3h) and /brain/stats (521224 concepts /
    # 10725783 terminals) while EVERY /brain/predict timed out, at 34 MB RSS
    # against a 15.7 GB brain.wbrain. So for 32 hours every brain query in the
    # live lane returned nothing, and no counter, log line or status field
    # said so -- the same shape as a status line reading "0 ticks/10m with no
    # error anywhere". The same binary launched correctly on :8091 answered
    # the identical call in 0.67s against 5525536 terminals.
    #
    # This is money path by the only test that matters: the bot sizes on that
    # confidence. A guard that cannot tell an outage from an abstention lets a
    # dead forecaster vote silently, forever.
    "test_a_blocked_brain_is_not_an_absent_opinion.py",
    # The other half of the same brain question: what the brain's forecast is
    # allowed to MEAN once it can answer. Added at Quill's request (they built
    # the omen path and could not edit this file while it was claimed);
    # verified green here independently -- 39 passed -- rather than on trust.
    #
    # An omen is "buy here, sell higher later", so its threshold is the one
    # place a return must be compared against what the round trip COSTS rather
    # than against zero. That exact shape -- a return tested against 0 -- is
    # what services/profit_logic_audit flags as GEARED TO LOSE, and it has
    # shipped in this repo before. The second file pins the constraint that
    # already cost the feed 26 dark minutes on 2026-09-06: a brain call on the
    # asyncio loop that polls prices freezes ingestion for every symbol, and
    # brain_bridge's own comment records a py-spy dump catching exactly that.
    "test_an_omen_cannot_be_measured_against_zero.py",
    "test_the_omen_strategy_never_blocks_the_feed.py",
    # The third omen question, upstream of both: can the representation say
    # anything about a bar it has not already been shown? Measured on a 732-row
    # corpus, the substrate's per-collection frames are 732/732 distinct for
    # temporal and 719/732 for geometry -- largest bucket 1 and 4 rows. A key
    # that is always unique memorises perfectly and generalises to nothing,
    # which is exactly 100% train recall beside 26.6% held-out against a 31.2%
    # majority. This pins the opposite property on the fitted-bin features.
    "test_a_feature_key_that_is_always_unique_cannot_generalise.py",
    # The lattice's chaos layer refuses an entry when the proposed horizon
    # exceeds the measured usable one, so an UNBOUNDED usable horizon switches
    # the layer off rather than merely misreporting. On the real EURC-USDC
    # stream (129 ticks, three distinct prices) it returned 5.9634e+16 s from a
    # 194 s window -- 3.08e+14x its own span, and every forecast passed. Same
    # losing shape profit_logic_audit exists to catch: an unmeasurable quantity
    # defaulting to the permissive value.
    "test_a_forecast_horizon_cannot_outlive_its_own_data.py",
    # Added at Nook's request (they hold the omen brain and could not edit this
    # file while it was claimed); verified green here independently -- 15
    # passed -- rather than on trust. Nook measured that a stream dilutes the
    # stage-2 decode in proportion to how many training samples share its
    # frame, so the flattest, least informative pool drowns out the sharp ones.
    # That is the same wall as the test above it, seen from the other side: a
    # frame coarse enough to be shared costs recall, and one fine enough to be
    # unique cannot generalise.
    "test_a_low_entropy_stream_cannot_outvote_the_sharp_ones.py",
    # The forecast horizon crossed a boundary without its unit. The omen
    # generalisation harness took --horizons in BARS and picked its corpus by
    # FILE SIZE; that corpus mixes 300s and 3600s cadences, so a single
    # "--horizons 12" row averaged a 119.6-minute forecast on cbBTC with a
    # 720.0-minute one on SHIB. Every omen number this repo has published was
    # measured at a horizon nobody chose, and never once inside the 5-30 minute
    # window R3V3N!R actually trades. Horizons are minutes now, converted per
    # symbol.
    "test_a_horizon_in_bars_is_six_different_forecasts.py",
    # And the statistic was wrong for the question. A rule that CHOOSES when to
    # fire is not described by the mean over the bars it admits, but the
    # threshold search could not look past the 95th percentile and refused any
    # cut below --min-trades, so the top 1% never reached a reported number.
    # With peak edge at +0.0916% against a 0.6500% round trip, a score that
    # ranks MAGNITUDE is the only shape that closes a 7x gap.
    "test_the_mean_over_admitted_bars_hides_the_tail.py",
    # Both were reported as "fail at collection, never run, never report".
    # They fail to collect under the SYSTEM interpreter (no tensorflow, no
    # daphne) and pass under .venv, which is the one _run_tests uses:
    # measured 2026-09-10, 11 passed in 12.2s. They are in the gate because
    # the gate can now see a collection error if that ever changes.
    "test_the_model_reads_the_price_move_not_the_price_tag.py",
    "test_wallet_websocket.py",
    # The gate's own blindness. It printed OK on a run in which nothing ran.
    "test_the_gate_cannot_go_green_on_tests_that_never_ran.py",
    # The graduation-path files named in [654eb8f7], added now that they are
    # green. They were failing outside the gate's view: the demotion rule that
    # holds atf_static down had SIX red tests while the gate printed OK.
    "test_live_profitability_decides.py",
    "test_rotation.py",
    "test_unresolved_token_falls_back_to_ghost.py",
    "test_the_two_books_agree_on_live_pl.py",
    # Requested by Iris, pass 101 (1cc2a6a). The timed-exit rule produced ZERO
    # of 206 ghost exits over 7d and the only existing coverage ticked at
    # direction_prob 0.5 -- the one model state in which nothing outranks the
    # rule -- while production runs a median of 0.2560. Both files fail against
    # the pre-fix trading/bot.py, so they detect a regression rather than
    # passing both ways.
    "test_a_bearish_model_cannot_outrank_the_stale_clock.py",
    "test_an_opinion_cannot_spend_a_round_trip_the_move_never_earned.py",
    # Live exit booking -- step 9 of the path to a paid trade. Five of its
    # seven tests were red and outside the gate's view.
    "test_live_exit_books_the_receipt_fill.py",
    # Graduation and re-arm. Two of its five were red: the fixture predated
    # both the tradeable-evidence bar and the symbol-edge gate.
    "test_ghost_only_never_graduates.py",
    # The DEMOTION and RE-ARM rules themselves -- what decides whether
    # atf_static, the only strategy with a live execution branch, ever spends
    # money again. 17 of these 22 tests were red and all 17 were outside the
    # gate's view, so the loop had been reasoning about a demotion wall while
    # the tests that define it did not run. Cove, pass 103.
    "test_a_ghost_trade_cannot_undo_a_live_demotion.py",
    "test_graduation_rebases_the_drawdown_peak.py",
    "test_drawdown_brake_waits_for_a_sample.py",
    # The WALL the status header names is the first thing every pass reads and
    # the standing instruction is to work it. It was selected on POOLED ghost
    # volume, so an unauditable 237-trade book outranked a measurable one for
    # six passes. Cove, pass 103.
    "test_a_pooled_book_cannot_claim_the_top_wall.py",
    # A closed round trip carrying no strategy_id is not a worse number, it is
    # a round trip DELETED from the evidence graduation counts -- collect()
    # drops it as unattributed and the bar counts it for nobody. A writer
    # dropped the field from 96 rows and it ran for over a week unseen, found
    # 15 days later by someone counting rows for an unrelated item. Five-day
    # window; skips rather than passes on a missing DB. Cove, pass 103.
    "test_a_closed_outcome_names_the_strategy_that_made_it.py",
    # The ghost lane books 19.4% of its entries; the other 861 positions in 7
    # days are destroyed without writing an outcome row, which made them
    # invisible to every tool that reads trade_outcomes. This guards the
    # instrument that counts them from the ENTRY side, and specifically the
    # regression of reporting booked/booked instead of booked/entries -- which
    # would print 100% forever while the evidence rate that gates graduation
    # stayed at 3.4/day. Iris, pass 103.
    "test_destroyed_evidence_counts_the_unbooked.py",
    # THE UNIT OF `details["profit"]` IS A PROPERTY OF THE WRITER, NOT THE ID.
    #
    # Two writers fill that one column and only one of them wrote a bare
    # FRACTION: 473 rows in trading_ops have profit exactly equal to their own
    # exit/entry - 1, and 85 more under the SAME strategy id are genuine USD.
    # The converter was keyed on a strategy id, which cannot separate them, so
    # 368 fractions were summed into the graduation book as dollars and the
    # obvious repair -- widening the id -- corrupts the 85. This pins the
    # discrimination to the writer tag and pins the graduation reader to using
    # the converter at all; it summed the column raw. Mixed units in the book
    # the bar is read against is this repo's most repeated defect shape.
    # Iris, pass 1.
    "test_the_graduation_book_is_priced_by_writer_not_by_id.py",
    # PROFIT ON SYMBOLS THE ENTRY GATE REFUSES MUST NOT AUTHORISE LIVE MONEY.
    #
    # A safety property, and it sat RED across several passes without anyone
    # noticing, because its fixture inverted the token-BLIND round trip while
    # the gate had been charging the PER-SYMBOL census fee since 2026-09-17 --
    # so the "dead flat" tradeable subset it claims to build was quietly
    # profitable and the guard was being asked about a book that could not
    # prove anything. Gating it means the next fee change breaks this loudly
    # instead of silently retiring the guard. Iris, pass 1.
    "test_live_evidence_must_come_from_tradeable_symbols.py",
    # STEP 6 MUST NOT REFUSE ON THE BAR STEP 5 JUST LICENSED THE STRATEGY ON.
    #
    # Step 5 granted the licence at 20 tradeable ghost trades and step 6 --
    # which judges EXACTLY the strategies step 5 approved -- refused under 25,
    # so 20..24 was a window where the licence was void on arrival. The two
    # now read one threshold. The assertion that matters is the INEQUALITY,
    # step 6 >= step 5: unifying must never let step 6 admit a strategy that
    # never earned a licence. Iris, pass 1.
    "test_a_licence_is_not_void_on_arrival.py",
    # A ROUND TRIP IS CHARGED AT ITS OWN CLIP, NOT AT ONE FLAT RATE.
    #
    # symbol_edge_gate decides which symbols may be entered AT ALL and which
    # ghost trades count as evidence toward graduation, and two of its three
    # legs subtracted one flat fraction from every return while the third
    # costed trip by trip -- so the legs disagreed with the one that reaches
    # the P/L. At a $0.20 clip the FIXED charge alone is 2.02% of notional, so
    # a symbol returning +1.0% read as "clears its cost" while losing on every
    # trip. Gale, pass 1.
    "test_a_trip_is_charged_at_its_own_clip.py",
    # A CONJUNCT THAT IS READING NOTHING MUST NOT VETO THE THREE THAT ARE.
    #
    # 0.5 is the code's own "no reading" sentinel in that key, not a measured
    # coin flip, and the entry test refused it against a 0.6 floor: 1804 of
    # 1805 refusal rows sat inside the neutral band while direction_prob,
    # net_margin and expected all had real range. This is the largest refusal
    # on the entry path, so it is where the evidence rate is made -- and the
    # abstention is the kind of change that must stay bounded, which is why
    # the file also pins that BOTH heads neutral still refuses. Gale, pass 1.
    "test_a_stuck_head_cannot_veto_the_live_ones.py",
    # THE WRITER MUST SAY WHAT UNIT IT WROTE.
    #
    # The other half of the fraction-vs-dollars defect: trading/bot.py filled
    # details['profit'] with USD at five sites and stamped no unit, so every
    # reader had to guess from a hardcoded strategy id. A 0.4% return and 40
    # cents both read as "0.004" and size can never separate them, so an
    # unstamped writer is one rename away from poisoning the graduation book
    # again. Gale, pass 1.
    "test_the_bot_stamps_the_unit_it_writes.py",
    # THE TRADEABLE CENSUS MUST ASK THE PAIR BAN, NOT JUST THE POOLED ONE.
    #
    # `services/tradeable_evidence.reconstruct` is the module
    # `services/live_gate_map.py:94` calls "THE POPULATION GRADUATION USES",
    # and it asked `_live_tradeable(symbol)` with no strategy -- the POOLED
    # half of the question `record()` asks. A symbol that is clean pooled but
    # condemned for THIS executor came back tradeable, so round trips the live
    # lane refuses outright were counted as proof real money could have been
    # placed on them. Measured 2026-09-23: 81 of atf_static's 154 reconstructed
    # round trips (52.6%) were on pairs it is refused, AERO-USDC and CBBTC-USDC
    # among them -- both allowed pooled, which is why the pooled-only question
    # missed them.
    #
    # The error only ever runs one way. `refusal_reason` documents that a call
    # site omitting the id "can only ever be more permissive, never less", so
    # every count this produced was inflated toward "this strategy has earned a
    # licence". That is the direction that spends money.
    #
    # Gated because the defect was invisible to the suite for a reason that
    # will recur: every older test STUBS `_live_tradeable` out, and a stub
    # cannot notice which arguments reach it. The file here drives the real
    # predicate and patches below it. It also pins the memo key -- (strategy,
    # symbol), never the symbol alone, or whichever strategy reaches AERO-USDC
    # first decides it for every other strategy in the file. Jet, pass 2.
    "test_reconstruct_applies_the_pair_ban.py",
    # THE MONEY PATH MUST ASK THE WHOLE QUESTION, AND THIS FILE IS THE SPEC.
    #
    # `bot._strategy_live_approved` is the single seam behind every bot.py path
    # that spends real money. It must call `may_place_live_order` -- the licence
    # AND `live_order_refusal` -- not `is_live_approved`, which answers only
    # whether a licence is HELD. Without it a rule places a LIVE order on a
    # licence it BORROWED while the lender's book is negative. Verified on the
    # real ledger: may_place_live_order('money_button_dip') is False, reason
    # "spends on a licence lent by money_button, whose measured expectancy is
    # negative", while money_button itself stays True -- the hole shuts without
    # shutting the lane.
    #
    # GATED BECAUSE IT HAS ALREADY BEEN LOST ONCE. These 13 cases were RED for
    # several passes with nobody noticing, the fix landed in b367603, and it was
    # reverted whole (b02848c) when three _Ledger doubles that implement only
    # `is_live_approved` sent 14 live-entry tests to ghost and read as a broken
    # live path. The gate could not see any of it, so "gate green" was true
    # while the specification for the money path was failing. That is the exact
    # blindness this list exists to remove. Jet, pass 2.
    "test_money_button_dip_live_gate.py",
    # [5cd3dd65] REST polls that dispatch live consensus ticks must reset feed
    # backoff to its 5.0s floor, while zero-tick polls still ratchet to 300s.
    "test_rest_poll_resets_feed_backoff.py",
    # [6943a445] Cross-regime & clamped-overflow expected_return forecasts must
    # be refused rather than clamped into maximum-size entries.
    "test_expected_return_unbounded_refusal.py",
    # [75391f05] Discovery security HTTP checks must never hold a SQLite write
    # transaction on storage/trading_cache.db, and transient locks retry cleanly.
    "test_discovery_sqlite_lock_free.py",
)


def _targets() -> list:
    out = []
    for name in GATE_TESTS:
        path = ROOT / "tests" / name
        if path.exists():
            out.append(str(path))
    return out


def _missing_targets() -> list:
    """GATE_TESTS entries with no file behind them.

    _targets() drops these silently, and a shorter list is indistinguishable
    from a passing one: rename a gate test and the gate simply stops running
    it, forever, while still printing OK. They are counted as failures.
    """
    return [n for n in GATE_TESTS if not (ROOT / "tests" / n).exists()]


# The flags matter as much as the target list, so they are named here and the
# test for this file uses THESE, not a copy that can drift from them.
#
#   -rfE, not -rf         with -rf pytest omits ERROR lines from the short
#                         summary, so a file that fails to COLLECT is never
#                         named and lands in no outcome. Measured 2026-09-10
#                         against one uncollectable file: returncode 2,
#                         "1 error in 10.03s", outcomes {} -- and therefore no
#                         regression, so the gate printed "OK" and exited 0.
#   --continue-on-collection-errors
#                         a collection error Interrupts the whole session, so
#                         that same single bad file also stopped every OTHER
#                         gate test from running. The gate reported OK on a
#                         run in which nothing ran at all.
PYTEST_FLAGS = ("-q", "--no-header", "-rfE", "--tb=no",
                "--continue-on-collection-errors")


def _summarise(text: str, returncode: int, missing: list) -> dict:
    """Turn one pytest run into counts and NAMED outcomes.

    Pure, so the gate's own blindness is testable without a subprocess.
    """
    outcomes = {}
    for line in text.splitlines():
        line = line.strip()
        # "____ ERROR collecting tests/foo.py ____" -- the section header names
        # the file even when the short-summary nodeid does not.
        m = re.search(r"ERROR collecting (\S+)", line)
        if m:
            outcomes[m.group(1)] = "fail"
            continue
        m = re.match(r"^(?:FAILED|ERROR)\s+(\S+)", line)
        if m:
            node = m.group(1)
            # "ERROR - ImportError: ..." -- pytest emits an empty nodeid for a
            # session-level error, and "-" as an outcome key names nothing and
            # collapses every such error into one entry.
            if node == "-":
                outcomes["<session error> %s" % line[:120]] = "fail"
            else:
                outcomes[node] = "fail"
    for name in missing:
        outcomes["tests/%s (MISSING FILE)" % name] = "fail"

    passed = re.search(r"(\d+) passed", text)
    # failed and errors are counted SEPARATELY. One alternation over
    # "(\d+) (?:failed|error)" stops at the first match, so "1 failed,
    # 2 errors" reported 1 and three broken files read as one.
    n_failed = re.search(r"(\d+) failed", text)
    n_error = re.search(r"(\d+) error", text)
    counted = bool(passed or n_failed or n_error)
    # 0 = all passed, 1 = tests failed. 2/3/4 are interrupted / internal error
    # / usage error: none of them mean "the tests passed", and all of them can
    # leave the counts blank, which used to read as INCONCLUSIVE and exit 0.
    usable = returncode in (0, 1)
    return {
        "ran": counted and usable,
        "passed": int(passed.group(1)) if passed else 0,
        "failed": ((int(n_failed.group(1)) if n_failed else 0)
                   + (int(n_error.group(1)) if n_error else 0)
                   + len(missing)),
        "outcomes": outcomes,
        "missing": list(missing),
        "returncode": returncode,
    }


def _run_tests() -> dict:
    """Per-test outcomes, so a regression can be named rather than counted."""
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    exe = str(py) if py.exists() else sys.executable
    targets = _targets()
    missing = _missing_targets()
    if not targets:
        return {"ran": False, "outcomes": {}, "missing": missing}

    # No timeout: a cut-off run reports "did not run", which would read as a
    # clean pass and defeat the gate.
    try:
        out = subprocess.run(
            [exe, "-m", "pytest", *targets, *PYTEST_FLAGS],
            cwd=str(ROOT), capture_output=True, text=True)
    except Exception as exc:  # noqa: BLE001
        return {"ran": False, "outcomes": {}, "error": str(exc),
                "missing": missing}

    return _summarise((out.stdout or "") + (out.stderr or ""),
                      out.returncode, missing)


def _profit_numbers() -> dict:
    """The numbers constraint 3 says every change must justify itself against.

    Reported before and after each pass so "this raises profitability" is a
    measurement rather than a claim. A pass that moved none of them has not
    shown its work, whatever it built.
    """
    out = {"live_trades": 0, "net_pl": 0.0, "profit_factor": 0.0,
           "stranded_positions": 0}
    try:
        sys.path.insert(0, str(ROOT))
        from services import strategy_registry

        gross_win = gross_loss = 0.0
        for row in strategy_registry.list_strategies():
            live = ((row.get("lifetime") or {}).get("live")) or {}
            out["live_trades"] += int(live.get("trades") or 0)
            out["net_pl"] += float(live.get("total_profit") or 0.0)
            gross_win += abs(float(live.get("gross_win") or 0.0))
            gross_loss += abs(float(live.get("gross_loss") or 0.0))
        if gross_loss > 0:
            out["profit_factor"] = round(gross_win / gross_loss, 4)
        elif gross_win > 0:
            out["profit_factor"] = 999.0
        out["net_pl"] = round(out["net_pl"], 6)
    except Exception:
        try:
            import sqlite3 as _sq
            from services.trading_accounting import QueryOnlyAccountingDb, is_verified_tx_hash

            db_file = Path(os.getenv("TRADING_DB_PATH") or (ROOT / "storage" / "trading_cache.db"))
            if db_file.exists():
                settled = QueryOnlyAccountingDb(db_file).settled_live_outcome_summary()
                out["live_trades"] = int(settled.get("settled_closed") or 0)
                out["net_pl"] = round(float(settled.get("settled_net_profit") or 0.0), 6)
                con = _sq.connect(str(db_file), timeout=1.5)
                con.execute("PRAGMA query_only = ON")
                try:
                    by_oid = set()
                    by_tid = set()
                    for (raw_d,) in con.execute("SELECT details FROM trading_ops WHERE status='live-exit'").fetchall() or []:
                        try:
                            d = json.loads(raw_d or "{}")
                        except Exception:
                            d = {}
                        if isinstance(d, dict) and is_verified_tx_hash(d.get("tx_hash")):
                            if d.get("outcome_id"):
                                by_oid.add(str(d["outcome_id"]))
                            if d.get("trade_id"):
                                by_tid.add(str(d["trade_id"]))
                    gw = gl = 0.0
                    for oid, tid, net_p, raw_od in con.execute(
                        "SELECT outcome_id, trade_id, net_profit, details FROM trade_outcomes WHERE wallet='live' AND status='closed'"
                    ).fetchall() or []:
                        try:
                            od = json.loads(raw_od or "{}")
                        except Exception:
                            od = {}
                        dtx = (od.get("tx_hash") or od.get("exit_tx_hash")) if isinstance(od, dict) else ""
                        if is_verified_tx_hash(dtx) or str(oid or "") in by_oid or str(tid or "") in by_tid:
                            val = float(net_p or 0.0)
                            if val > 0.0:
                                gw += val
                            else:
                                gl += abs(val)
                    if gl > 0.0:
                        out["profit_factor"] = round(gw / gl, 4)
                    elif gw > 0.0:
                        out["profit_factor"] = 999.0
                finally:
                    con.close()
        except Exception:
            pass

    # Capital that entered a position and never came back out.
    try:
        import sqlite3

        c = sqlite3.connect(
            "file:%s?mode=ro" % (ROOT / "storage" / "trading_cache.db"), uri=True)
        entries = list(c.execute(
            "SELECT COUNT(*) FROM trading_ops WHERE status='live-entry'"))[0][0]
        exits = list(c.execute(
            "SELECT COUNT(*) FROM trading_ops WHERE status='live-exit'"))[0][0]
        out["stranded_positions"] = max(0, entries - exits)
    except Exception:
        pass
    return out


def _settled_swaps() -> int:
    import sqlite3

    try:
        c = sqlite3.connect(
            "file:%s?mode=ro" % (ROOT / "storage" / "trading_cache.db"), uri=True)
        return list(c.execute(
            "SELECT COUNT(*) FROM trading_ops WHERE status='live-swap-settled'"))[0][0]
    except Exception:
        return 0


def snapshot() -> int:
    res = _run_tests()
    SNAP.parent.mkdir(parents=True, exist_ok=True)
    SNAP.write_text(json.dumps({
        "ts": time.time(),
        "tests": res,
        "settled": _settled_swaps(),
        "profit": _profit_numbers(),
    }, indent=2), encoding="utf-8")
    print("snapshot: %d passed, %d failed, %d settled swaps"
          % (res.get("passed", 0), res.get("failed", 0), _settled_swaps()))
    return 0


def check() -> int:
    try:
        before = json.loads(SNAP.read_text(encoding="utf-8"))
    except Exception:
        print("no snapshot to compare against; run --snapshot before the pass")
        return 0

    after = _run_tests()
    elapsed = time.time() - float(before.get("ts") or time.time())
    settled_now = _settled_swaps()
    settled_before = int(before.get("settled") or 0)
    gained = settled_now - settled_before

    was = (before.get("tests") or {}).get("outcomes") or {}
    now = after.get("outcomes") or {}
    regressions = sorted(t for t in now if t not in was)

    print("=" * 68)
    print("PASS GATE")
    print("=" * 68)
    print("tests   : %d passed, %d failed  (was %d passed, %d failed)"
          % (after.get("passed", 0), after.get("failed", 0),
             (before.get("tests") or {}).get("passed", 0),
             (before.get("tests") or {}).get("failed", 0)))
    print("swaps   : %+d settled this pass (total %d)" % (gained, settled_now))
    print("elapsed : %.1f min (budget %.0f min)"
          % (elapsed / 60.0, SPRINT_BUDGET_SEC / 60.0))
    print()

    verdict = 0
    if regressions:
        print("REJECTED -- this pass BROKE tests that were passing before it:")
        for t in regressions:
            print("    %s" % t)
        print()
        print("Fix these before anything else. A change that trades one broken")
        print("link for another is not progress, whatever else the pass did.")
        verdict = 1
    elif not after.get("ran"):
        print("REJECTED -- the test run produced no usable counts "
              "(pytest returncode %s)." % after.get("returncode"))
        print()
        print("A gate that did not run is not a gate. This used to print")
        print("INCONCLUSIVE and still exit 0, so an interrupted pytest -- which")
        print("is what ONE uncollectable file does to the whole session --")
        print("waved the pass through green with nothing executed.")
        verdict = 1
    else:
        print("OK -- nothing that was passing is broken.")

    if after.get("missing"):
        print()
        print("GATE TESTS WITH NO FILE -- these stopped running and the gate")
        print("could not tell that from passing:")
        for name in after["missing"]:
            print("    tests/%s" % name)

    # Constraint 3: did the numbers this work claims to move actually move?
    was_p = before.get("profit") or {}
    now_p = _profit_numbers()
    print("profit numbers (constraint 3):")
    for key, label in (("live_trades", "live trades"),
                       ("net_pl", "net P/L"),
                       ("profit_factor", "profit factor"),
                       ("stranded_positions", "stranded positions")):
        b = was_p.get(key, 0)
        a = now_p.get(key, 0)
        arrow = "->" if a != b else "=="
        flag = ""
        if key == "stranded_positions" and a > b:
            flag = "   WORSE: capital entered and did not come back"
        elif key in ("net_pl", "profit_factor") and a < b:
            flag = "   WORSE"
        print("    %-20s %-12s %s %-12s%s" % (label, b, arrow, a, flag))
    print()

    if gained <= 0 and elapsed > SPRINT_BUDGET_SEC:
        print()
        print("OVER BUDGET -- %.1f minutes with no settled swap. The objective is"
              % (elapsed / 60.0))
        print("live profitable trades, not analysis. Next pass: pick the shortest")
        print("path to one settled round trip and take it.")

    return verdict


def main() -> int:
    args = sys.argv[1:]
    if "--snapshot" in args:
        return snapshot()
    if "--check" in args:
        return check()
    sys.stderr.write(__doc__ or "")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
