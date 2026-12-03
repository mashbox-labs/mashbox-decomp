#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int total_sms;
    int reserve_sms;
    int waves_per_sm;
    int active_blocks;
    uint64_t completed_steps;
} mbx_grid_cfg_t;

__attribute__((noinline))
int compute_grid_blocks(int total_sms, int reserve, int waves_per_sm) {
    (void)reserve;
    if (total_sms <= 0 || waves_per_sm <= 0) {
        return -1;
    }
    return total_sms * waves_per_sm;
}

__attribute__((noinline))
int launch_persist_kernel(mbx_grid_cfg_t *cfg) {
    if (!cfg) {
        return -1;
    }
    int blocks = compute_grid_blocks(cfg->total_sms, cfg->reserve_sms, cfg->waves_per_sm);
    if (blocks <= 0) {
        return -1;
    }
    cfg->active_blocks = blocks;
    cfg->completed_steps += (uint64_t)blocks;
    return blocks;
}

__attribute__((noinline))
void report_telemetry(const mbx_grid_cfg_t *cfg) {
    if (!cfg) {
        return;
    }
    printf("mbx_engine: sms=%d reserve=%d blocks=%d steps=%llu\n",
           cfg->total_sms,
           cfg->reserve_sms,
           cfg->active_blocks,
           (unsigned long long)cfg->completed_steps);
}

int main(int argc, char **argv) {
    mbx_grid_cfg_t cfg = {
        .total_sms = (argc > 1) ? atoi(argv[1]) : 70,
        .reserve_sms = (argc > 2) ? atoi(argv[2]) : 2,
        .waves_per_sm = 4,
        .active_blocks = 0,
        .completed_steps = 0,
    };

    if (launch_persist_kernel(&cfg) < 0) {
        fprintf(stderr, "mbx_engine: launch failed\n");
        return 1;
    }
    report_telemetry(&cfg);
    return 0;
}
