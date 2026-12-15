# ADR 0010 - Beans target series: a variety change, not a rename

## Status

Accepted. Corrects the beans claims in ADR 0006.

## Context

The data holds three wholesale beans records:

- `Beans`, KG, five markets, 2006-01 to 2021-11.
- `Beans (dry)`, 90 KG, five markets, 2006-01 to 2020-03.
- `Beans (rosecoco)`, 90 KG, eighteen markets, 2021-01 to 2026-08.

The two old records behave as the same product in two units. They share five market ids and 636 market-months, and their prices agree closely: the median ratio of per-kg `Beans` to `Beans (dry)` divided by 90 is 0.967, with an interquartile range of 0.875 to 1.029. This is the same pattern as maize in ADR 0007, where plain `Maize` KG is the per-kg old leg and `Maize (white)` is the bags-only old record.

The successor uses new market ids. Only Eldoret (185) keeps its id. Applying the ADR 0007 map leaves four markets that carry both eras:

- Eldoret, 185 to 185. Old leg ends 2019-07. New leg has 26 observed months, 2021-02 to 2025-06, with a 14-month gap from 2023-06 to 2024-09.
- Nairobi, 184 to 4626 Kangemi. Old leg ends 2021-11. New leg has 31 observed months, 2021-04 to 2026-08, with an 8-month gap from 2023-10 to 2024-07.
- Kisumu, 186 to 5671 Kibuye. Old leg ends 2019-07. New leg has 16 observed months, 2021-03 to 2022-10, with a 3-month gap from 2021-07 to 2021-11.
- Nakuru, 1850 to 5669 Wakulima. Old leg ends 2021-02. New leg has 30 observed months, 2021-01 to 2024-06, with a 3-month gap from 2021-05 to 2021-09.

Mombasa, 191 to 5672 Kongowea, has no `Beans (rosecoco)` rows at all. It drops out. The new era gives 16 to 31 observed months per market, spread over spans of 20 to 65 months.

Overlap between the old per-kg leg and the new leg is six market-months: Nairobi 2021-06, 2021-09 to 2021-11 (4 months) and Nakuru 2021-01 to 2021-02 (2 months). Eldoret and Kisumu have a gap instead: the old leg ends 2019-07 and the new leg starts 2021-02 or 2021-03.

`Beans (dry)` retail is not an alternative. It runs 2006-01 to 2026-09 in 36 markets, with four markets ending in 2020-12. The description of it as ending 2020-12 in five markets does not match the data, and retail is not the target in any case.

## Decision

Model wholesale beans in KES per kg. The old leg is `Beans` (KG). The new leg is `Beans (rosecoco)` in 90 KG bags, divided by 90. Spliced per market, the successor wins any overlapping market-month, per the ADR 0007 rule.

`Beans (dry)` is the bags-only old record, not the old leg. It is excluded from the target series. It stays in the data and its coverage is recorded, because it reaches 2020-03 in all five old markets while the per-kg leg reaches only 2019-07 in Eldoret and Kisumu. Choosing it would add the bag/90 assumption to every old row and would still leave the same gap before 2021.

The ADR 0007 map applies unchanged: 184 to 4626, 186 to 5671, 1850 to 5669, 191 to 5672, and 185 to 185. The four markets are Eldoret, Kangemi (Nairobi), Kibuye (Kisumu) and Wakulima (Nakuru). Mombasa is excluded because the successor has no rows in its successor market, not for a data-quality judgement.

The switch crosses a variety change, so a level shift at the splice is expected. The splice inspection must show the gap or the overlap and the level shift as separate features, not one smooth line.

Comparability between dry and rosecoco cannot be tested distributionally: the two records overlap in only six market-months. What can be checked is whether the shift is a step and whether volatility is stable across it. If the shift is a step with stable volatility, splice and record the shift. If it brings a volatility break or the levels diverge, do not splice.

Fallback if the test fails: build a new-era-only panel from 2021-01, score that with the same harness, and report that the beans run does not support a spliced series. An honest negative result is the acceptable outcome.

## Consequences

ADR 0006's two beans claims were wrong. The old leg is `Beans` KG, not `Beans (dry)`; the successor runs in eighteen markets, not five; four markets splice after the market map, not five; and Mombasa drops out. ADR 0006 now points here.

The old era ends 2019-07 in Eldoret and Kisumu, so those markets carry an 18- and 19-month gap before the new era. The panel leaves those months unobserved and does not interpolate.

The scored history is the new era. The 2022-2026 test window is new-variety data; the old era is splice context. Kibuye's new era ends in 2022-10, so it contributes one test year. The beans run therefore tests a new-variety model against a short and irregular new-variety history, which is a weaker position than maize and should be reported as such.

The splice inspection plot must show the Eldoret and Kisumu gaps and the level shift, not only a continuous line.