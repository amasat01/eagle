/* SPDX-License-Identifier: Apache-2.0 */

/* The branch costs of the AUTO units of the fixture libraries (test/fixture_unit.c, test/fixture_device.c), one source for them and for the
 * recording, made once with the old stack, of what it decides on them (frozen). Each row is
 *   flags, arith32, arith64, special32, special64, loads, gathers, chain32, chain64, chain_special32, chain_special64, stores
 * with EG_BRANCH_* flags (each branch of these fixtures states its own host loop vectorised, except "scalar"). "rare" prices a cheap branch beside a heavy one, "even" two equal
 * heavy branches, "heavy" a cheap branch beside one so costly that compute dominates a launch even on a device, "scalar" two cheap scalar branches (splitting never pays). */
#define AUTO_COST_rare_0 3u, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_rare_1 3u, 0, 40, 0, 20, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_even_0 3u, 0, 40, 0, 20, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_even_1 3u, 0, 40, 0, 20, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_scalar_0 2u, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_scalar_1 2u, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_heavy_0 3u, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_heavy_1 3u, 0, 40, 0, 300000, 2, 0, 0, 0, 0, 0, 2
/* "unpriced" is "heavy" with the loop of its heavy branch left out of the counts and EG_BRANCH_UNPRICED (8u) set on the branch, as the library
 * states a branch holding a loop with a run-time bound and no maximum; "heavy" is the same kernel with the maximum stated, priced at its trips. */
#define AUTO_COST_unpriced_0 3u, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_unpriced_1 11u, 0, 40, 0, 0, 2, 0, 0, 0, 0, 0, 2
/* "blind" is "heavy" with the vectorisation verdict of both branches unstated (the branches run scalar): the same counts, the other verdict. */
#define AUTO_COST_blind_0 2u, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 2
#define AUTO_COST_blind_1 2u, 0, 40, 0, 300000, 2, 0, 0, 0, 0, 0, 2
