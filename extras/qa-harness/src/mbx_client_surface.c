#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Opaque client context layout (compiled stripped):
 *   +0x00: uint32_t magic
 *   +0x08: uint64_t session_id
 *   +0x10: const char *endpoint
 *   +0x18: uint32_t port
 */
struct mbx_client_ctx {
    uint32_t magic;
    uint32_t reserved0;
    uint64_t session_id;
    const char *endpoint;
    uint32_t port;
    uint32_t flags;
};

_Static_assert(offsetof(struct mbx_client_ctx, magic) == 0x00, "magic offset");
_Static_assert(offsetof(struct mbx_client_ctx, session_id) == 0x08, "session_id offset");
_Static_assert(offsetof(struct mbx_client_ctx, endpoint) == 0x10, "endpoint offset");
_Static_assert(offsetof(struct mbx_client_ctx, port) == 0x18, "port offset");

static const char *const k_route_snapshot = "/v1/kv/snapshot";
static const char *const k_route_batch = "/v1/batch/status";
static const char *const k_infer_url = "https://api.mashbox.local/v1/infer";
static const char *const k_agent_sock = "/run/mbx/agent.sock";

__attribute__((noinline))
int init_client_ctx(void *raw_ctx, uint64_t session_id, int use_batch) {
    struct mbx_client_ctx *ctx = (struct mbx_client_ctx *)raw_ctx;
    if (!ctx) {
        return -1;
    }
    const char *reserve_env = getenv("MBX_PERSIST_SM_RESERVE");
    uint32_t reserve_val = reserve_env ? (uint32_t)strtoul(reserve_env, NULL, 10) : 2u;

    ctx->magic = 0x4D425831u;
    ctx->session_id = session_id;
    ctx->endpoint = use_batch ? k_route_batch : k_route_snapshot;
    ctx->port = 8443u + reserve_val;
    ctx->flags = reserve_val;
    return 0;
}

__attribute__((noinline))
int format_client_banner(const void *raw_ctx, char *out, size_t cap) {
    const struct mbx_client_ctx *ctx = (const struct mbx_client_ctx *)raw_ctx;
    if (!ctx || !out || cap == 0) {
        return -1;
    }
    if (ctx->magic != 0x4D425831u) {
        return -2;
    }
    return snprintf(out, cap,
                    "sid=%llu route=%s port=%u infer=%s sock=%s",
                    (unsigned long long)ctx->session_id,
                    ctx->endpoint ? ctx->endpoint : k_route_snapshot,
                    ctx->port,
                    k_infer_url,
                    k_agent_sock);
}

int main(int argc, char **argv) {
    struct mbx_client_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));

    int use_batch = (argc > 1 && atoi(argv[1]) != 0);
    if (init_client_ctx(&ctx, 0xCAFE0001ULL, use_batch) != 0) {
        return 1;
    }
    char buf[256];
    int n = format_client_banner(&ctx, buf, sizeof(buf));
    if (n < 0) {
        return 2;
    }
    puts(buf);
    return 0;
}
