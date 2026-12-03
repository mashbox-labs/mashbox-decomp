/* POSIX networking and framing structures for fast-decomp. */

struct tlv_header {
    uint16_t type;
    uint16_t flags;
    uint32_t length;
};

struct http_request_ctx {
    int32_t fd;
    uint32_t state;
    const char *method;
    const char *path;
    const char *host;
    void *headers;
    void *body;
    size_t body_len;
    size_t content_length;
    int32_t status_code;
    uint32_t flags;
};

struct ring_buffer {
    uint8_t *data;
    size_t capacity;
    size_t head;
    size_t tail;
    size_t mask;
    uint32_t flags;
};
