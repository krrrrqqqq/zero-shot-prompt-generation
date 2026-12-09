# Results (primary seed 0; lenient parser unless stated)

## Table A. Test accuracy, pooled over tasks

| Condition | Correct / n | Accuracy, % | Strict-parser accuracy, % | Format-valid, % |
|---|---|---|---|---|
| manual | 158 / 300 | 52.7 | 52.7 | 100.0 |
| zero_shot | 156 / 300 | 52.0 | 35.7 | 60.3 |
| random | 171 / 300 | 57.0 | 41.0 | 66.3 |
| adaptive | 171 / 300 | 57.0 | 41.0 | 66.3 |

## Table B. Paired contrasts on test (95% stratified paired bootstrap)

| Contrast | Diff, pp | 95% CI, pp | Only A correct | Only B correct | McNemar exact p | Strict-parser diff, pp (95% CI) |
|---|---|---|---|---|---|---|
| adaptive-random | 0.0 | [-4.0, 4.0] | 20 | 20 | 1.000 | 0.0 [-4.0, 4.0] |
| zero_shot-manual | -0.7 | [-5.3, 4.0] | 25 | 27 | 0.890 | -17.0 [-22.3, -11.7] |
| random-zero_shot | 5.0 | [-1.0, 11.0] | 52 | 37 | 0.137 | 5.3 [-0.7, 11.0] |
| adaptive-zero_shot | 5.0 | [-1.7, 11.7] | 63 | 48 | 0.184 | 5.3 [-1.3, 12.0] |
| adaptive-manual | 4.3 | [-2.3, 11.3] | 64 | 51 | 0.263 | -11.7 [-18.7, -4.7] |
| random-manual | 4.3 | [-1.7, 10.3] | 52 | 39 | 0.208 | -11.7 [-18.0, -5.3] |

H1 (non-inferiority, delta = 5.0 pp): lower bound -5.3 pp -> non-inferior = False
H2 (adaptive > random): diff 0.0 pp [-4.0, 4.0] -> supported = False

## Table C. Per-task test accuracy, %

| Task | n | manual | zero_shot | random | adaptive | adaptive-random, pp [95% CI] |
|---|---|---|---|---|---|---|
| boolean_expressions | 100 | 70.0 | 63.0 | 73.0 | 73.0 | 0.0 [0.0, 0.0] |
| navigate | 100 | 58.0 | 57.0 | 51.0 | 51.0 | 0.0 [-12.0, 13.0] |
| object_counting | 100 | 30.0 | 36.0 | 47.0 | 47.0 | 0.0 [0.0, 0.0] |

## Table D. Dev-test gap of the selected instruction, pp (dev - test)

| Task | zero_shot | random | adaptive |
|---|---|---|---|
| boolean_expressions | 60.0 - 63.0 = -3.0 | 62.5 - 73.0 = -10.5 | 62.5 - 73.0 = -10.5 |
| navigate | 60.0 - 57.0 = 3.0 | 72.5 - 51.0 = 21.5 | 65.0 - 51.0 = 14.0 |
| object_counting | 22.5 - 36.0 = -13.5 | 32.5 - 47.0 = -14.5 | 32.5 - 47.0 = -14.5 |

## Table E. Search cost (all tasks, dev side)

| Condition | Generator calls | Generator tokens | Dev target calls | Dev target tokens | Total search tokens | GPU seconds |
|---|---|---|---|---|---|---|
| manual | 0 | 0 | 0 | 0 | 0 | 0 |
| zero_shot | 3 | 565 | 0 | 0 | 565 | 6 |
| random | 36 | 6588 | 1440 | 163895 | 170483 | 141 |
| adaptive | 36 | 9387 | 1440 | 167856 | 177243 | 148 |

adaptive_vs_random: extra tokens 6760, extra correct test items 0, tokens per extra correct item None

random_vs_zero_shot: extra tokens 169918, extra correct test items 15, tokens per extra correct item 11327.866666666667

adaptive_vs_zero_shot: extra tokens 176678, extra correct test items 15, tokens per extra correct item 11778.533333333333

## Table F. Replicates (generator seeds): pooled test accuracy, %

| Seed | manual | zero_shot | random | adaptive | adaptive-random, pp [95% CI] | zero_shot-manual, pp [95% CI] |
|---|---|---|---|---|---|---|
| 0 | 52.7 | 52.0 | 57.0 | 57.0 | 0.0 [-4.0, 4.0] | -0.7 [-5.3, 4.0] |
| 1 | 52.7 | 45.0 | 60.7 | 55.0 | -5.7 [-9.0, -2.3] | -7.7 [-15.3, 0.3] |
| 2 | 52.7 | 48.0 | 48.3 | 51.7 | 3.3 [-0.7, 7.3] | -4.7 [-10.7, 1.3] |

## Table G. Frozen instructions (primary seed)

**boolean_expressions**

- manual: Evaluate the Boolean expression. Apply 'not' first, then 'and', then 'or', and respect parentheses. Reply with only True or False.
- zero_shot: Translate each Boolean expression into its corresponding truth value (True or False) based on whether it evaluates to true or false when evaluated in Python using the `eval` function.
- random: Generate the truth value of a given Boolean expression consisting of True, False, NOT, AND, OR, and Parentheses based on the provided input string.
- adaptive: Generate the truth value of a given Boolean expression consisting of True, False, NOT, AND, OR, and Parentheses based on the provided input string.

**navigate**

- manual: Track your position on a grid while following the instructions in order, keeping track of which way you are facing. If you end where you started, answer Yes; otherwise answer No. Reply with only Yes or No.
- zero_shot: Translate each movement instruction into coordinates on a 2D grid (positive moves forward or right, negative backward or left). Start at the origin (0,0) facing north. Check if after executing all movements, your position matches exactly back to the starting coordinates. If it does, say "Yes". Otherwise, say "No".
- random: Analyze each direction given in steps and determine if any turn sequence brings the agent back to its initial position after completing all movements.
- adaptive: Determine if given movement instructions can return to the starting point by simulating the sequence on graph paper or in two-dimensional space.

**object_counting**

- manual: Read the list, keep only the items that belong to the category asked about, and add up their quantities (an item without a number counts as one). Reply with only the final number in digits.
- zero_shot: Given a list of items including quantities, count how many items fall into a specified category.
- random: Generate the total number of items in the specified category from the provided list of items.
- adaptive: Generate the total number of items in the specified category from the provided list of items.
