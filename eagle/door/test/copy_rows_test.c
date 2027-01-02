/* SPDX-License-Identifier: Apache-2.0 */

/*
 * One library copy never runs another's context. The door library is loaded twice, from its own file and from a copy of it; each
 * load is a library copy with its own state. A context of one copy, live or freed, is refused by the other (BAD_REQUEST, nothing
 * of it read or written), and stays usable, or stays refused as freed, in its own.
 *
 * Usage: copy_rows_test <door library>
 */
#include "row_util.h"

#include <dlfcn.h>
#include <stdlib.h>

struct copy {
    void* handle;
    eg_status (*ctx_new)(const struct eg_ctx_settings*, eg_ctx**);
    eg_status (*ctx_free)(eg_ctx*);
    eg_status (*ctx_info)(eg_ctx*, struct eg_ctx_info*);
    eg_status (*error)(eg_ctx*, char*, size_t, size_t*);
};

static int open_copy(struct copy* c, const char* path) {
    c->handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (c->handle == NULL) return 0;
    *(void**)&c->ctx_new = dlsym(c->handle, "eg_ctx_new");
    *(void**)&c->ctx_free = dlsym(c->handle, "eg_ctx_free");
    *(void**)&c->ctx_info = dlsym(c->handle, "eg_ctx_info");
    *(void**)&c->error = dlsym(c->handle, "eg_error");
    return c->ctx_new && c->ctx_free && c->ctx_info && c->error;
}

static int copy_file(const char* from, const char* to) {
    FILE* in = fopen(from, "rb");
    FILE* out = in ? fopen(to, "wb") : NULL;
    char buf[65536];
    size_t n;
    int ok = in && out;
    while (ok && (n = fread(buf, 1, sizeof(buf), in)) > 0) ok = fwrite(buf, 1, n, out) == n;
    if (in) fclose(in);
    if (out) fclose(out);
    return ok;
}

static eg_ctx* make(struct copy* c) {
    struct eg_ctx_settings s;
    memset(&s, 0, sizeof(s));
    s.struct_size = sizeof(s);
    s.abi_major = EG_DOOR_VERSION_MAJOR;
    eg_ctx* ctx = NULL;
    return c->ctx_new(&s, &ctx) == EG_OK ? ctx : NULL;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: copy_rows_test <door library>\n");
        return 2;
    }
    char second[4096];
    snprintf(second, sizeof(second), "%s.copy", argv[1]);
    struct copy a, b;
    const int loaded = copy_file(argv[1], second) && open_copy(&a, argv[1]) && open_copy(&b, second);
    row_check(loaded, "the door library loaded twice, from its file and from a copy of it");
    if (!loaded) return 1;
    eg_ctx* ca = make(&a);
    eg_ctx* cb = make(&b);
    row_check(ca && cb && ca != cb, "each library copy makes a context");
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    char text[128] = "untouched";
    size_t len = 77;
    row_check(b.ctx_info(ca, &info) == EG_BAD_REQUEST && info.struct_size == sizeof(info) && info.member == 0,
              "a live context of another library copy is refused BAD_REQUEST and nothing is written");
    row_check(b.error(ca, text, sizeof(text), &len) == EG_BAD_REQUEST && strcmp(text, "untouched") == 0 && len == 77,
              "eg_error of another copy's live context is refused and writes nothing");
    row_check(b.ctx_free(ca) == EG_BAD_REQUEST && a.ctx_info(ca, &info) == EG_OK, "eg_ctx_free of another copy's live context is refused and the context stays usable in its own copy");
    row_check(a.ctx_free(ca) == EG_OK, "the owning copy frees its context");
    row_check(b.ctx_info(ca, &info) == EG_BAD_REQUEST && b.error(ca, text, sizeof(text), &len) == EG_BAD_REQUEST && strcmp(text, "untouched") == 0,
              "a freed context of another library copy is refused too, and its text is not read");
    row_check(a.ctx_info(ca, &info) == EG_BAD_REQUEST && a.error(ca, text, sizeof(text), &len) == EG_OK && strcmp(text, "context: freed by the caller") == 0,
              "in its own copy a freed context is refused as freed");
    row_check(b.ctx_info(cb, &info) == EG_OK, "the other copy's own context runs through all of it");
    b.ctx_free(cb);
    remove(second);
    return row_failures ? 1 : 0;
}
