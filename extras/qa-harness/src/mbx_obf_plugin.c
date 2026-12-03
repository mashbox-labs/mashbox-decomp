#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* XOR-0x5A encoded telemetry URL (41 bytes, no plaintext in rodata). */
static const uint8_t g_enc_telemetry_url[41] = {
    0x32, 0x2e, 0x2e, 0x2a, 0x29, 0x60, 0x75, 0x75,
    0x2e, 0x3f, 0x36, 0x3f, 0x37, 0x3f, 0x2e, 0x28,
    0x23, 0x74, 0x37, 0x3b, 0x29, 0x32, 0x38, 0x35,
    0x22, 0x74, 0x36, 0x35, 0x39, 0x3b, 0x36, 0x75,
    0x2c, 0x68, 0x75, 0x32, 0x3f, 0x3b, 0x36, 0x2e,
    0x32
};

/* Standard API hashes:
 *   ror13("VirtualAlloc")   = 0x91AFCA54
 *   djb2("GetProcAddress")  = 0xCF31BB1F
 */
#define HASH_ROR13_VIRTUAL_ALLOC   0x91AFCA54u
#define HASH_DJB2_GET_PROC_ADDRESS 0xCF31BB1Fu

__attribute__((noinline))
uint64_t mba_combine_offsets(uint64_t x, uint64_t y) {
    /* Linear MBA identity for (x + y): (x ^ y) + 2 * (x & y). */
    uint64_t x_xor_y = x ^ y;
    uint64_t x_and_y = x & y;
    __asm__ volatile("" : "+r"(x_xor_y), "+r"(x_and_y));
    return x_xor_y + (2ULL * x_and_y);
}

__attribute__((noinline))
uint64_t opaque_guard_dispatch(uint64_t x, uint64_t payload) {
    /* Invariant: x * (x + 1) is always even, so ((x * (x + 1)) & 1) == 0 is always true. */
    uint64_t next = x + 1ULL;
    __asm__ volatile("" : "+r"(next));
    uint64_t prod = x * next;
    __asm__ volatile("" : "+r"(prod));
    if ((prod & 1ULL) == 0ULL) {
        return payload ^ 0x5A5A1337ULL;
    }
    return (payload * 0xDEAD0001ULL) + 0xBEEF0002ULL;
}

__attribute__((noinline))
size_t decode_telemetry_url(char *out, size_t cap) {
    size_t n = sizeof(g_enc_telemetry_url);
    if (!out || cap <= n) {
        return 0;
    }
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = g_enc_telemetry_url[i];
        __asm__ volatile("" : "+r"(b));
        out[i] = (char)(b ^ 0x5Au);
    }
    out[n] = '\0';
    return n;
}

__attribute__((noinline))
uint32_t hash_ror13_ascii(const char *s) {
    uint32_t h = 0;
    while (*s) {
        h = (h >> 13) | (h << 19);
        h += (uint8_t)(*s++);
    }
    return h;
}

__attribute__((noinline))
uint32_t hash_djb2_ascii(const char *s) {
    uint32_t h = 5381u;
    while (*s) {
        h = ((h << 5) + h) + (uint8_t)(*s++);
    }
    return h;
}

__attribute__((noinline))
int lookup_plugin_api(uint32_t api_hash) {
    if (api_hash == HASH_ROR13_VIRTUAL_ALLOC) {
        return 101;
    }
    if (api_hash == HASH_DJB2_GET_PROC_ADDRESS) {
        return 202;
    }
    return -1;
}

int main(int argc, char **argv) {
    uint64_t a = (argc > 1) ? strtoull(argv[1], NULL, 0) : 0x1000ULL;
    uint64_t b = (argc > 2) ? strtoull(argv[2], NULL, 0) : 0x42ULL;
    uint64_t sum = mba_combine_offsets(a, b);
    uint64_t gated = opaque_guard_dispatch(sum, b);

    char url_buf[64];
    size_t len = decode_telemetry_url(url_buf, sizeof(url_buf));

    int slot1 = lookup_plugin_api(HASH_ROR13_VIRTUAL_ALLOC);
    int slot2 = lookup_plugin_api(HASH_DJB2_GET_PROC_ADDRESS);
    uint32_t h1 = (argc > 3) ? hash_ror13_ascii(argv[3]) : 0u;
    uint32_t h2 = (argc > 3) ? hash_djb2_ascii(argv[3]) : 0u;

    printf("sum=%llu gated=%llu url_len=%zu url=%s slots=%d,%d extra=%x,%x\n",
           (unsigned long long)sum,
           (unsigned long long)gated,
           len,
           url_buf,
           slot1,
           slot2,
           h1,
           h2);
    return 0;
}
