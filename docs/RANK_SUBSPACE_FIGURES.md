# Reading the goal-rank subspace figures

A plain guide to the figures in `figures/rank_subspaces/`, made by `run_rank_subspaces.py`. The
method follows Xie et al. 2022 and is described in `RNN_LOG.md` (2026-10-02 and 2026-10-03).
The formal method is in [methods/06_rank_subspaces.md](methods/06_rank_subspaces.md).

Every file name starts with the date and time it was made, `<YYYY-MM-DD_HHMM>`, written `<date>`
below. There are three kinds of figure:
- **`<date>_<rollout>[_<third>_place_<removed|kept>].png`:** a 12-panel summary, one per recording.
  - A recording is one network and one behaviour policy.
  - Each summary covers one third of the leg, with place removed or kept.
  - Files without the suffix are the first runs: the late third, place removed.
  - An untrained twin has summaries of its own, `<date>_<rollout>_untrained_<third>_place_<...>.png`.
- **`<date>_<rollout>_maps_by_window.png`:** a one-page comparison of the rank maps across thirds of
  the leg, one per network.
- **`<date>_compare_<name>_<third>_place_<removed|kept>.png`:** nets beside their untrained twins,
  in the comparison pages below.

## Terms used throughout

- **Rank.** Goals are counted from the one the agent is heading to:
  - *now* is the current target;
  - *next* is the goal after it, then *next+1* and *next+2*.
  - With 4 goals, *next+2* is also the goal the agent has just left.
- **Leg.** The path from one reward to the next.
  - *Early / mid / late* means the first, middle or last third of a leg's steps.
  - Only legs after the first lap are used, once every goal has been found.
- **Held-out loops.** The 151 loops the network never trained on, in any rotation. Every number in
  these figures comes from them.
- **Place removed.** The average activity at each place is subtracted first, so whatever the
  agent's current location explains is gone. *Place kept* means raw activity.
- **A rank's plane and its map.** Take one rank, say *next*.
  - For each of the 9 nodes, find the average activity pattern when that node is the *next* goal.
  - The two directions along which these 9 patterns differ most form a plane inside the 128-unit
    activity. That plane is the rank's subspace.
  - Plotting each node at its position in the plane gives the rank's map.

## The 12-panel summary

The title gives the network and recording, how many steps were used, which third of the leg they
came from, and whether place was removed.

### Top row: one map per rank

- **What it shows.** Each rank's 9 nodes, joined wherever the maze has a corridor.
  - The map is only rotated, flipped and scaled to line up with the maze. So a perfect code looks
    like the 3×3 maze.
  - All four panels share one scale, so a bigger map means that rank's goal location is encoded
    more strongly.
- **disparity.** How different the layout is from the maze after that alignment.
  - 0 means identical.
  - Around 0.7 or more is what random node labels give.
- **p.** How often a random relabelling of the 9 nodes fits the maze as well. It uses 10,000
  tries, so 0.0001 is the smallest possible value.
- **place code** (place-kept figures only). The fit you would get from a code made only of place,
  on the same steps. If the real map is no better, place alone could explain it. This code gives
  each place a random pattern, so it understates how well place can fake a map; the maps-by-window
  page has the stronger check.
- **What a conveyor of maps predicts:** a maze-shaped map, with low disparity, in every panel.

### Middle row: are the ranks' planes separate?

1. **Variance explained** (left).
   - How much of the difference between a rank's 9 node patterns its first 1, 2, 3… directions
     capture.
   - The dotted line marks 2, the plane we use.
   - About 0.7–0.8 at 2 means the code is nearly flat, like a map.
2. **First principal angle.**
   - For each pair of ranks, the smallest angle between their planes. 90° means completely
     separate; 0° means they share a direction.
   - The **diagonal** is the same rank estimated twice, from two random halves of the loops. That
     is the noise floor: if two estimates of one plane differ by 15°, a 15° gap between two ranks
     means nothing.
   - Separate planes give off-diagonals far above the diagonal.
3. **VAF** (variance accounted for).
   - How much of the row rank's map survives when it is projected onto the column rank's plane. 1
     means it fits entirely, so the plane is shared; 0 means none of it does.
   - Read it row to column; it is not symmetric.
   - The diagonal again uses two halves of the same rank, which shows what "same plane" looks like
     given the noise.
   - Separate planes give off-diagonals near 0.
4. **Real vs ranks shuffled** (right).
   - Red dots are the real angle for each pair of ranks.
   - Grey bars are the middle 95% of angles after shuffling, within each episode, which goal
     counts as which rank. This keeps everything else but destroys rank structure, and the planes
     then nearly coincide.
   - Real separation shows as red dots far above the grey bars.

### Bottom row: can each rank's goal be read out, and only that rank's?

Every decoder is trained on some held-out loops and tested on others it never saw, over 10 rounds.

1. **Within-rank accuracy** (left). How often a decoder names the right node for its rank's goal.
   Chance (dashed line) is 1 in 9. The lines are:
   - *logistic, place removed*: the main decoder;
   - *logistic, raw activity*: the same decoder with place left in;
   - *2D bottleneck*: Xie's decoder, described in item 3;
   - *place alone*: the best guess from the agent's current place only. This measures the
     confound. Where it is high, that rank's goal can be guessed just from where the agent is
     standing, as with 'now' late in a leg and next+2 early.
2. **Logistic cross-rank** (4×4).
   - Each row is the decoder built for one rank. Each column shows how often its answer is the
     goal at that column's rank.
   - The diagonal is the decoder's own accuracy. An off-diagonal answers questions such as "does
     the *next* decoder give the *next+1* goal?"
   - The four goals are always different nodes, so a strong diagonal pushes the off-diagonals down
     by itself. So compare each off-diagonal with the **grey number** at the end of its row: how
     often that decoder picks any one particular non-goal node.
   - An off-diagonal about equal to the grey number means no mixing between ranks.
3. **2D-bottleneck cross-rank.** The same table for Xie's decoder. Each rank's decoder has to
   squeeze activity into just 2 numbers, a position in a plane. All ranks then share one learned
   read-out map (M) from that plane to the 9 nodes.
4. **Bottleneck layout M** (right).
   - That shared read-out map, drawn with the maze's corridors. It shows the decoder with the
     median fit out of 100.
   - M starts out random. If it ends up shaped like the maze, the decoders found one spatial map
     that all four ranks use.
   - The title gives the median p across the 100 decoders.

In place-kept figures, the heatmaps and the bottleneck decoder use raw activity.

## The maps-by-window page

Columns are now, next, next+1 and next+2. Rows come in three groups, one per third of the leg, and
each group has three rows:
- **place kept:** the maps from raw activity. Under each one, how well place alone decodes that
  rank in that third: the confound measure.
- **= place part:** the maps made only by the part of activity that place explains, i.e. the
  average activity at each place.
- **+ rest (place removed):** the maps from everything else.

Because the analysis is linear, *kept = place part + rest* exactly. The three rows share one scale,
so you can see how much of each map comes from place.

**Reading a column:**
- **A big maze in the place part, with a small shapeless rest, means place carries that rank's map
  in that third.** For example:
  - 'now' late in the leg, when the agent is next to its goal;
  - next+2 early in the leg, when it is standing on the goal it just left.
- **A maze in the rest means goal memory beyond place,** as in every rank mid-leg.
- **next and next+1** have almost no place part anywhere.

The networks' own place code is itself a maze map, so a place part can look as clean as a genuine
goal map. That is why this page, not the place-code reference in the summary figures' titles, is
the test of whether a place-kept map is more than place.

## The comparison pages (2026-10-22)

Made by `run_rank_subspaces.py --compare` from saved results. Every net is shown beside its
untrained twin: the same net at step 0, driven by the same inputs. A curriculum run's step 0 is
already trained, so its twin is its source run's step 0. Any network that is driven by its inputs
keeps a fading trace of recent places, so the twin shows what that trace alone lays out.

**Size on these pages.**
- Untrained nets are 3.8–17 times quieter than trained ones in root total variance, and 4.7–34
  times after place. So maps are drawn relative to each recording's own activity, on one scale for
  the page.
- **size** is a rank's node vectors over the root of the recording's total variance: after place,
  or of the activity with place kept.
- size² / 9 is the share of that variance the rank's goal carries. Size 1 is about 11%; size 0.15
  is 0.25%.
- A drawn map is only its plane's part, so it is drawn at size × √(share in 2 dims). A one-hot code
  has 0.25–0.32 of itself in the plane, 0.25 exactly and 0.32 as planted. It is drawn at 0.5–0.57
  of its size.

**`<date>_compare_<name>_mid_place_<removed|kept>`: one page per set of nets.**
- `<name>` is the `--name` given, `nets` by default. The pages so far are one per arm: `rl`,
  `dagger`, `stateful` and `window`.
- **Layout.** Two rows per net: the net, then its twin, pale. The columns are now, next, next+1 and
  next+2, then the first-angle matrix with the split-half floor on its diagonal.
- **Under each map:**
  - disparity and p;
  - "2 dims", the share of the rank's node vectors in its plane: about 0.7–0.99 for a map,
    0.25–0.32 for a one-hot of 9 nodes;
  - "decoded", the logistic decoder on held-out loops: place removed, or raw activity with place
    kept.
  - With place kept, a third line gives the map a code of place alone makes on the same steps.
- **What learning added** is what the net row has and the twin row lacks.
- **A tiny twin map can still pass p.** The twins' 'next' is small and distorted, yet passes the
  map test in 7 of 12. Read 'next' from its decoding and size.

**`<date>_compare_arms_mid_place_<removed|kept>`: the four net types on one page.**
- **Top.** One row per arm, its GRU s2: RL, DAgger, the stateful observer and the window observer.
- **Bottom.** Four panels by rank, every net filled and its twin open, coloured by arm:
  - the decoder, with chance dashed;
  - the share in 2 dims, with a one-hot dashed;
  - the smallest angle to another rank's plane;
  - the size.
- **The two observer arms have near-identical twins per cell and seed**, so their open dots nearly
  coincide. The twins are equal over the first 25 steps and within 4.9e-4 after.
- **How to read it.** A rank learned beyond the input trace sits above its twin in the decoder and
  in size, and apart from the other ranks in angle. The 12 nets of the pages, place removed and
  mid-leg, against their twins:

| rank | decoded: nets; twins | size: nets; twins | smallest angle above the twin's |
|---|---|---|---|
| now | 0.48–1.00; 0.43–0.54 | 0.78–1.82; 0.60–0.81 | 12 of 12 |
| next | 0.37–0.99; 0.14–0.22 | 0.64–1.47; 0.13–0.18 | 11 of 12 |
| next+1 | 0.46–0.98; 0.31–0.50 | 0.65–1.21; 0.32–0.50 | 12 of 12 |
| next+2 | 0.77–1.00; 0.81–0.97 | 0.77–1.12; 1.07–1.39 | 12 of 12 |

- **'now', 'next' and next+1** sit above their twins in decoder and size in every net.
  - 'now' does so only narrowly in RL's leaky net: decoded 0.48 against its twin's 0.44, size 0.78
    against 0.60.
  - 'next' sits apart in angle in 11 of 12. The stateful GRU s3 has 48.9° against its twin's 49.3°.
- **next+2, the goal just left,** is decoded about as well by its twin: the nets differ by −0.04 to
  +0.08. It is smaller than its twin's in every net. Its angle alone rises above the twin's: in RL
  and DAgger 40–54° against 4–12°, e.g. 51° against 6° in RL's GRU s3.
