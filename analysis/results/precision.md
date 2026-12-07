Float vs. double ray math (640x360, checker sky, camera at r = 20, 1 spp).
A pixel differs if any channel is off by more than 2.5/255. Reference: double, adaptive 0.002.
Sanity check: double build after the change vs. the milestone render: 0.0000% differ.

| Step setting | Float vs. double | Double vs. reference | Float vs. reference | CPU time double / float (s) |
|---|---|---|---|---|
| adaptive 0.02 (default) | 0.001% | 0.001% | 0.002% | 0.17 / 0.17 |
| adaptive 0.005 | 0.002% | 0.000% | 0.002% | 0.74 / 0.67 |
| adaptive 0.002 | 0.005% | 0.000% | 0.005% | 1.81 / 1.72 |
| fixed 0.03 | 0.004% | 0.000% | 0.004% | 1.75 / 1.55 |
