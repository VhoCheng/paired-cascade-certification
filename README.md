# Screening corrective line openings during a transmission disturbance using partial cascade simulations

After a line trips, opening another line may relieve present loading while changing how much demand will remain supplied if a second outage occurs. This project compares two switching actions on the same post-outage network. The operator can compare any number of feasible alternatives with the same proposal. A pair comprises two whole-network simulations under the same prospective outage and relay settings.

![Switching review after an observed line outage](figures/switching-workflow.jpg)

## One incident on IEEE 57

Line 3 has tripped. The operator can keep the remaining topology or open line 32. Both actions pass the present-state AC screen. The loss comparison follows subsequent overload trips in a DC cascade model.

At 2% lower demand and scheduled generation, seven equally weighted continuations were replayed at one common pair of relay settings. Their mean additional unserved demand was **55.91 MW** for keeping the topology relative to opening line 32. A single realizable setting above the 50 MW allowance suffices to exclude that alternative under the model. The example uses the reported adverse setting for this operating point.

Run the example with Python 3 from the repository root:

```sh
python3 review_example.py
```

The example reads [seven contingency outcomes](data/ieee57-line3.csv). The identifier 0 denotes no further outage. The two loss columns contain terminal unserved demand in MW. The script checks the shared settings and calculates the signed, equally weighted difference from those recorded outcomes.

## When can the comparison stop?

In the memoryless overload model, two actions that reach the same surviving topology and ratings at a common setting have the same future terminal loss. This can settle the difference while further lines still trip. In the IEEE 118 replay, 1,322 of the 1,485 matched-state stops were followed by additional line trips in the independently completed trajectories. The [matched-state data](data/matched-states.csv) give the operating state, setting index, number of stops, number followed by a later trip, work with the stopping rule off/on, comparison counts and maximum loss error in MW.

![IEEE 118 matched-state replay](figures/matched-states.png)

## What arrives before the review deadline?

The separate equal-time comparison used eight CPU workers per method on 22 IEEE 57 operating states with 48 alternatives. At one second the completed-cascade global and local search excluded 23 alternatives and the paired bounds excluded 11. At three seconds the paired bounds had excluded 30 and cleared 12. Each completed-sampling method had excluded 27. The endpoints are recorded in the [deadline table](data/reporting-deadlines.csv). The method labels are paired bounds (paired), resolved regions only (resolved), completion only (wait), Sobol sampling (sobol), and global and local search (local).

![Decisions received with equal processor allocations](figures/time-to-verdict.png)

These judgments apply to the tested operating states and DC overload assumptions. The separate quasi-steady AC replay left all 48 comparisons pending at the 50 MW allowance. Further study data are available from the corresponding author on request.
