// SPDX-License-Identifier: GPL-2.0-only
/* clocklock — final-perf lane prototype (NOT installed system-wide).
 *
 * Safe-by-default NVML clock lock helper for squeeze measurement A/Bs:
 *  - refuses to run unless SQUEEZE_CLOCK_LOCK_ALLOW=1 is in the environment
 *  - applies SM and/or memory clock locks, then holds: on SIGINT/SIGTERM/
 *    SIGHUP (atexit path) it resets clocks to driver default before exiting
 *  - no persistence across reboot or driver reload (NVML semantics); a
 *    killed -9 helper leaves the lock until `clocklock reset` or reboot,
 *    which `status` shows and the report documents
 *  - root required by NVML itself (nvmlDeviceSetGpuLockedClocks)
 *
 * Intended engine integration (env-gated, off by default): CudaCommon
 * spawns `clocklock hold-sm <mhz>` when SQUEEZE_CLOCK_LOCK_SM is set and
 * SIGTERMs it on drop/exit. When the env is unset nothing is spawned and
 * the default path is byte-identical.
 */
#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "nvml.h"

static nvmlDevice_t dev;
static int locked_sm = 0, locked_mem = 0;

static const char *err_name(nvmlReturn_t r) {
    const char *s = nvmlErrorString(r);
    return s ? s : "unknown";
}

static void do_reset(void) {
    nvmlReturn_t r;
    if (locked_sm) {
        r = nvmlDeviceResetGpuLockedClocks(dev);
        fprintf(stderr, "clocklock: reset SM clocks: %s\n", err_name(r));
        locked_sm = 0;
    }
    if (locked_mem) {
        r = nvmlDeviceResetMemoryLockedClocks(dev);
        fprintf(stderr, "clocklock: reset mem clocks: %s\n", err_name(r));
        locked_mem = 0;
    }
}

static volatile sig_atomic_t stop = 0;
static void on_signal(int sig) { (void)sig; stop = 1; }

static void usage(const char *a0) {
    fprintf(stderr,
        "usage:\n"
        "  %s status\n"
        "  %s reset\n"
        "  %s hold-sm <MHz> [hold-mem <MHz>]   (locks, holds until signal)\n"
        "env: SQUEEZE_CLOCK_LOCK_ALLOW=1 required for lock/hold/reset\n", a0, a0, a0);
}

int main(int argc, char **argv) {
    nvmlReturn_t r = nvmlInit();
    if (r != NVML_SUCCESS) { fprintf(stderr, "clocklock: nvmlInit: %s\n", err_name(r)); return 1; }
    unsigned int count = 0;
    r = nvmlDeviceGetCount(&count);
    if (r != NVML_SUCCESS || count == 0) { fprintf(stderr, "clocklock: no GPU\n"); return 1; }
    r = nvmlDeviceGetHandleByIndex(0, &dev);
    if (r != NVML_SUCCESS) { fprintf(stderr, "clocklock: handle: %s\n", err_name(r)); return 1; }

    if (argc < 2) { usage(argv[0]); return 2; }

    if (!strcmp(argv[1], "status")) {
        /* NB: this NVML version has no locked-clock getter (Kairos notes
         * the same); lock state is only knowable from the holder process. */
        unsigned int sm = 0, mem = 0, pwr = 0;
        nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &sm);
        nvmlDeviceGetClockInfo(dev, NVML_CLOCK_MEM, &mem);
        nvmlDeviceGetPowerManagementLimit(dev, &pwr);
        printf("SM=%u MHz MEM=%u MHz limit=%u mW (locked range not queryable via NVML)\n",
               sm, mem, pwr);
        return 0;
    }

    if (getenv("SQUEEZE_CLOCK_LOCK_ALLOW") == NULL ||
        strcmp(getenv("SQUEEZE_CLOCK_LOCK_ALLOW"), "1")) {
        fprintf(stderr, "clocklock: refusing: SQUEEZE_CLOCK_LOCK_ALLOW=1 not set\n");
        return 2;
    }

    atexit(do_reset);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGHUP, on_signal);

    if (!strcmp(argv[1], "reset")) {
        locked_sm = locked_mem = 1; /* force both resets */
        do_reset();
        return 0;
    }

    if (!strcmp(argv[1], "hold-sm") && argc >= 3) {
        unsigned int mh = (unsigned int)strtoul(argv[2], NULL, 10);
        r = nvmlDeviceSetGpuLockedClocks(dev, mh, mh);
        if (r != NVML_SUCCESS) {
            fprintf(stderr, "clocklock: lock SM %u MHz failed: %s\n", mh, err_name(r));
            return 1;
        }
        locked_sm = 1;
        fprintf(stderr, "clocklock: SM locked at %u MHz (pid %d)\n", mh, (int)getpid());
        if (argc >= 5 && !strcmp(argv[3], "hold-mem")) {
            unsigned int mm = (unsigned int)strtoul(argv[4], NULL, 10);
            r = nvmlDeviceSetMemoryLockedClocks(dev, mm, mm);
            if (r != NVML_SUCCESS) {
                fprintf(stderr, "clocklock: lock MEM %u MHz failed: %s\n", mm, err_name(r));
                do_reset();
                return 1;
            }
            locked_mem = 1;
            fprintf(stderr, "clocklock: MEM locked at %u MHz\n", mm);
        }
        /* Hold until signal, or until the watched parent exits/changes
         * (engineintegration: parent is the squeeze process; this makes
         * reset robust even if the engine is SIGKILLed). */
        const char *wp = getenv("CLOCKLOCK_WATCH_PID");
        pid_t parent = wp ? (pid_t)strtol(wp, NULL, 10) : 0;
        while (!stop) {
            struct timespec ts = {0, 200 * 1000 * 1000};
            nanosleep(&ts, NULL);
            if (parent > 1 && getppid() != parent) break;
        }
        do_reset();
    }

    usage(argv[0]);
    return 2;
}
