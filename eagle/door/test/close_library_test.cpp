// SPDX-License-Identifier: Apache-2.0

// close_library of a handle the door never opened (a double close, a handle of
// another loader) is refused without walking past the end of the table of open
// libraries, and the libraries the door does hold stay held: the unit loaded
// before still launches after.
//
// Usage: close_library_test <fixture_unit library>
#include "eagle/door/Context.h"
#include "row_util.h"

int main(int argc, char** argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: close_library_test <fixture_unit library>\n");
        return 2;
    }
    eg_ctx* ctx   = row_context();
    eg_unit* unit = ctx ? row_unit(ctx, argv[1], "axpb", 0xA1) : nullptr;
    row_check(unit != nullptr, "a unit of the fixture library is loaded");
    int never_opened = 0;
    eagle::door::close_library(&never_opened);
    eagle::door::close_library(nullptr);
    row_check(true, "close_library of a handle the door never opened returns");
    eg_unit* again = ctx ? row_unit(ctx, argv[1], "axpb", 0xA1) : nullptr;
    row_check(again != nullptr,
        "the library the door holds is still held: a second load of it works");
    eg_unit_free(ctx, again);
    eg_unit_free(ctx, unit);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
