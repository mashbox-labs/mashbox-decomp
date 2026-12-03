#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int (*mbx_mode_handler_t)(uint64_t arg);

__attribute__((noinline))
int handle_health(uint64_t arg) {
    printf("mode=health arg=%llu\n", (unsigned long long)arg);
    return (int)(arg & 0xFFu) + 1;
}

__attribute__((noinline))
int handle_infer(uint64_t arg) {
    printf("mode=infer tokens=%llu\n", (unsigned long long)arg);
    return (int)((arg * 3u) & 0xFFu) + 2;
}

__attribute__((noinline))
int handle_compact(uint64_t arg) {
    printf("mode=compact pages=%llu\n", (unsigned long long)arg);
    return (int)((arg >> 1) & 0xFFu) + 3;
}

__attribute__((noinline))
int handle_recovery(uint64_t arg) {
    printf("mode=recovery checkpoint=%llu\n", (unsigned long long)arg);
    return (int)((arg ^ 0xA5u) & 0xFFu) + 4;
}

static mbx_mode_handler_t handlers[4] = {
    handle_health,
    handle_infer,
    handle_compact,
    handle_recovery
};

__attribute__((noinline))
int dispatch(unsigned int mode, uint64_t arg) {
    if (mode >= 4u) {
        return -1;
    }
    mbx_mode_handler_t fn = handlers[mode];
    __asm__ volatile("" : "+r"(fn));
    return fn(arg);
}

int main(int argc, char **argv) {
    unsigned int mode = (argc > 1) ? (unsigned int)strtoul(argv[1], NULL, 0) : 0u;
    uint64_t arg = (argc > 2) ? strtoull(argv[2], NULL, 0) : 16ULL;
    int rc = dispatch(mode, arg);
    if (rc < 0) {
        fprintf(stderr, "mbx_dispatch_trace: invalid mode %u\n", mode);
        return 1;
    }
    return 0;
}
