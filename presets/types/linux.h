/* Linux x86-64 (SysV) common kernel/userspace structures for fast-decomp. */

struct list_head {
    struct list_head *next;
    struct list_head *prev;
};

struct iovec {
    void *iov_base;
    size_t iov_len;
};

struct sockaddr_in {
    uint16_t sin_family;
    uint16_t sin_port;
    uint32_t sin_addr;
    uint8_t sin_zero[8];
};

struct msghdr {
    void *msg_name;
    uint32_t msg_namelen;
    struct iovec *msg_iov;
    size_t msg_iovlen;
    void *msg_control;
    size_t msg_controllen;
    int32_t msg_flags;
};

struct __attribute__((packed)) epoll_event {
    uint32_t events;
    uint64_t data;
};

struct timespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};
