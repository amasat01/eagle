/* Recorded once from the old device reduction (policy ordered); frozen: do not edit. */
struct order_row {
    int bits;
    int64_t n;
    uint64_t sum[2];
};

static const struct order_row ORDER_ROWS[] = {
    { 32, 1, { 0x000000004d339b44ULL, 0x000000004d08856aULL } },
    { 32, 31, { 0x00000000cd995054ULL, 0x00000000cd646167ULL } },
    { 32, 32, { 0x00000000cd995054ULL, 0x000000004eaba6e5ULL } },
    { 32, 33, { 0x00000000cd4e9b48ULL, 0x000000004d3cf210ULL } },
    { 32, 1000, { 0x000000004d92eed5ULL, 0x00000000cf238de9ULL } },
    { 32, 65537, { 0x00000000cf82d682ULL, 0x00000000cfa76619ULL } },
    { 32, 1048576, { 0x00000000d18ef604ULL, 0x00000000514865a2ULL } },
    { 64, 1, { 0x41a673688ef75000ULL, 0x41a110ad3a71bc00ULL } },
    { 64, 31, { 0xc1b32a0a66fd23f3ULL, 0xc1ac8c2d0682645eULL } },
    { 64, 32, { 0xc1b32a0a6834a128ULL, 0x41d574dc98042e41ULL } },
    { 64, 33, { 0xc1a9d368cd077250ULL, 0x41a79e41de96f44aULL } },
    { 64, 1000, { 0x41b25ddad702e231ULL, 0xc1e471bd0d86c1b6ULL } },
    { 64, 65537, { 0xc1f05ad08c8d8c0dULL, 0xc1f4ecc2f465cd39ULL } },
    { 64, 1048576, { 0xc231dec06e5261feULL, 0x42290cb46e58eda4ULL } },
};
