#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MBX_MAX_PAYLOAD 256u

__attribute__((noinline))
int parse_fast_path(int fd, uint8_t *dst) {
    uint8_t scratch[1024];
    ssize_t len = read(fd, scratch, sizeof(scratch));
    if (len <= 0) {
        return -1;
    }
    /* Missing upper-bound check against MBX_MAX_PAYLOAD before memcpy. */
    memcpy(dst, scratch, (size_t)len);
    return (int)len;
}

__attribute__((noinline))
int parse_safe_path(int fd, uint8_t *dst) {
    uint8_t scratch[1024];
    ssize_t len = read(fd, scratch, sizeof(scratch));
    if (len <= 0) {
        return -1;
    }
    if ((size_t)len > MBX_MAX_PAYLOAD) {
        return -1;
    }
    memcpy(dst, scratch, (size_t)len);
    return (int)len;
}

int main(int argc, char **argv) {
    uint8_t frame[MBX_MAX_PAYLOAD];
    memset(frame, 0, sizeof(frame));

    int use_safe = (argc > 1 && atoi(argv[1]) != 0);
    int n = use_safe ? parse_safe_path(STDIN_FILENO, frame)
                     : parse_fast_path(STDIN_FILENO, frame);
    if (n < 0) {
        fprintf(stderr, "mbx_packet_parser: rejected\n");
        return 1;
    }
    printf("mbx_packet_parser: accepted=%d first=0x%02x\n", n, (unsigned)frame[0]);
    return 0;
}
