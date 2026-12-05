# Chapter 11, exercise 1

**Task.** Repeat the stress test of the worst week with blocks of 24, 168 and 720 hours (500 synthetic years each). How
does the range from the 5% to the 95% percentile change with the block size? Which block size would you choose, and
why?

**Answer.** Run `python solution.py` in this folder (it takes about a minute). The recorded run is at the end of
`outputs/ch11-1.txt`.

| Resampling of the residual | 5% | Median | 95% | Range |
|---|---|---|---|---|
| Plain bootstrap (chapter) | 13,645 | 13,683 | 13,720 | 75 MW |
| Blocks of 24 hours | 13,528 | 13,689 | 13,843 | 315 MW |
| Blocks of 168 hours | 13,507 | 13,683 | 13,867 | 361 MW |
| Blocks of 720 hours | 13,520 | 13,687 | 13,837 | 317 MW |

The real worst week of 2024 averaged 13,799 MW. (The 168-hour row differs a little from the chapter, 13,511 to 13,832
MW, because the random numbers are drawn in a different order: the chapter draws the plain and the block years from the
same generator.)

**The big step is from single values to blocks.** Every block size gives a range more than four times wider than the
plain bootstrap, and every one of them holds the real worst week. Between 24 and 720 hours, the range changes by less
than 50 MW, which is about as much as it changes from one set of 500 random years to another: the same 168-hour
blocks gave a range of 321 MW in the chapter and 361 MW here.

**Why 24 hours is already enough here.** The autocorrelation of the residual is 0.98 at lag 1 but only 0.28 at lag 24,
so most of the dependence between hours fades within a day. A block of a day keeps almost all of it.

**Choosing.** Use the rule of thumb of the chapter: take a block at least as long as the lag at which the
autocorrelation fades, so here 24 hours or more. Very long blocks have a cost: a year has only about 12 blocks of 720
hours, so the synthetic years are mostly the real year in a different order, with little variety. For a question about
weeks, a block of 168 hours is a safe choice: it keeps whole cold spells together and still gives 52 blocks per year.
