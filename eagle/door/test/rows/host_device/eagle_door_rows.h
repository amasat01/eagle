/* The door's own test rows (host weights and gemm routes), a fixed input of the door tests. */
#ifndef EAGLE_DOOR_ROWS_H
#define EAGLE_DOOR_ROWS_H

/* Host weights fitted on a 4-core Skylake-W Xeon (W-2125); lane rate per core is the all-cores figure over 4, chain seconds per core the all-cores figure times 4. */
/* Device weights are priors until a device calibration fits; lane rate, memory rate and chain seconds are read live (0). */
/* One X(target, vendor, family, model, arith32, special32, special64, launch_seconds, split_seconds, sort_seconds, lane_rate_per_core, memory_rate, cache_ratio, chain_seconds_per_core, vector_width) per row of dispatch cost weights: target 0 host or 1 device; the row of key 0, 0, 0 is the built-in one. */
#define EG_WEIGHT_ROWS(X) \
  X(0, 0, 0, 0, 1.495, 25.2, 122.0, 1.4e-6, 3.5e-10, 1.32e-8, 6125000000.0, 52100000000.0, 5.09, 9.2e-10, 8.0) \
  X(1, 0, 0, 0, 1.0, 20.0, 20.0, 5e-6, 5e-11, 1e-8, 0.0, 0.0, 4.0, 0.0, 1.0)

/* One X(target, family, model, dtype_bits, route) per row of gemm routes: target 1 device; family, model the compute capability's major, minor, both 0 the built-in row of the width; dtype_bits 32 or 64; route 0 direct (the unit's own kernel), 1 gemm. */
#define EG_GEMM_ROUTE_ROWS(X) \
  X(1, 0, 0, 32, 1) \
  X(1, 0, 0, 64, 1)

#endif /* EAGLE_DOOR_ROWS_H */
