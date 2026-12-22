# Average completed lap time by track

Model: visual checkpoint at step 104,297. Each track was evaluated once with a greedy policy.

| Track | Lap 1 (s) | Lap 2 (s) | Lap 3 (s) | Completed laps | Average completed lap (s) | Total progress (laps) | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Luigi Circuit | 43.211 | 49.256 | 57.213 | 3 | 49.893 | 3.0024 | Finished |
| Mario Circuit | 73.010 | — | — | 1 | 73.010 | 1.4767 | Stuck |
| Moo Moo Meadows | 54.792 | — | — | 1 | 54.792 | 1.0368 | Stuck |
| Mushroom Gorge | — | — | — | 0 | — | 0.1785 | Stuck |

The JSON traces record cumulative lap splits. Each lap duration is the difference between successive splits (or the first split for lap 1); the average uses **completed laps only**. Incomplete laps are excluded, so the averages for Mario Circuit and Moo Moo Meadows are each based on one lap, and no lap average is available for Mushroom Gorge. Total progress includes partial laps and is not used to calculate the averages.

These are elapsed in-game times for a full lap around each track, not time normalized by physical track length. Physical track lengths are not provided in the traces. Results are from a single episode per track and should not be interpreted as averages over independent races.