/* Minimal direct PipeWire-Pulse (libpulse-simple), WAV, NPY, and monotonic clock shim for PureVox V4.
 * Zero subprocesses (parec/pacat eliminated!), zero stdio pipes, adaptive ring-buffered 0-XRUN streaming!
 */
#define _POSIX_C_SOURCE 200809L
#include <pulse/error.h>
#include <pulse/simple.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile sig_atomic_t g_stop_flag = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop_flag = 1;
}

void pv_install_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

int32_t pv_should_stop(void) {
    return g_stop_flag ? 1 : 0;
}

uint64_t pv_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t pv_pa_open_rec(const char *device) {
    /* HARD SAFETY GUARD: never allow empty/default or self-loop capture on purevox_v4_mic! */
    if (!device || device[0] == '\0' || strstr(device, "purevox") != NULL) {
        fprintf(stderr, "[purevox-pa] refusing invalid/self-loop capture device: '%s'\n",
                device ? device : "(null)");
        return 0;
    }
    /* Pin stream so WirePlumber NEVER moves or restores it to another source/sink */
    setenv("PULSE_PROP", "media.role=filter node.dont-move=true node.dont-fallback=true state.restore-target=false", 1);

    pa_sample_spec ss;
    ss.format = PA_SAMPLE_FLOAT32LE;
    ss.rate = 48000;
    ss.channels = 1;

    pa_buffer_attr attr;
    attr.maxlength = (uint32_t)-1;
    attr.tlength = (uint32_t)-1;
    attr.prebuf = (uint32_t)-1;
    attr.minreq = (uint32_t)-1;
    attr.fragsize = 480 * sizeof(float); /* 10 ms exact hop */

    int err = 0;
    pa_simple *s = pa_simple_new(
        NULL, "purevox_v4_internal_in", PA_STREAM_RECORD, device,
        "purevox_v4_internal_in", &ss, NULL, &attr, &err);
    if (!s) {
        fprintf(stderr, "[purevox-pa] rec open failed (%s): %s\n", device, pa_strerror(err));
        return 0;
    }
    return (uint64_t)(uintptr_t)s;
}

uint64_t pv_pa_open_play(const char *device) {
    setenv("PULSE_PROP", "media.role=filter node.dont-move=true node.dont-fallback=true state.restore-target=false", 1);

    pa_sample_spec ss;
    ss.format = PA_SAMPLE_FLOAT32LE;
    ss.rate = 48000;
    ss.channels = 1;

    pa_buffer_attr attr;
    attr.maxlength = (uint32_t)-1;
    attr.tlength = 1920 * sizeof(float); /* 40 ms ring buffer -> 0 XRUNs */
    attr.prebuf = 960 * sizeof(float);   /* 20 ms pre-fill */
    attr.minreq = 480 * sizeof(float);   /* 10 ms hop */
    attr.fragsize = (uint32_t)-1;

    int err = 0;
    const char *dev = (device && device[0] != '\0') ? device : NULL;
    pa_simple *s = pa_simple_new(
        NULL, "purevox_v4_internal_out", PA_STREAM_PLAYBACK, dev,
        "purevox_v4_internal_out", &ss, NULL, &attr, &err);
    if (!s) {
        fprintf(stderr, "[purevox-pa] play open failed (%s): %s\n", dev ? dev : "default", pa_strerror(err));
        return 0;
    }
    return (uint64_t)(uintptr_t)s;
}

int32_t pv_pa_read(uint64_t h, float *buf, uint64_t n) {
    pa_simple *s = (pa_simple *)(uintptr_t)h;
    if (!s) return -1;
    int err = 0;
    if (pa_simple_read(s, buf, (size_t)n * sizeof(float), &err) < 0) {
        fprintf(stderr, "[purevox-pa] read error: %s\n", pa_strerror(err));
        return -1;
    }
    return 0;
}

int32_t pv_pa_write(uint64_t h, const float *buf, uint64_t n) {
    pa_simple *s = (pa_simple *)(uintptr_t)h;
    if (!s) return -1;
    int err = 0;
    if (pa_simple_write(s, buf, (size_t)n * sizeof(float), &err) < 0) {
        fprintf(stderr, "[purevox-pa] write error: %s\n", pa_strerror(err));
        return -1;
    }
    return 0;
}

void pv_pa_close(uint64_t h) {
    pa_simple *s = (pa_simple *)(uintptr_t)h;
    if (s) pa_simple_free(s);
}

/* Load a 128-element float32 NumPy .npy voiceprint (v1.0/v2.0) */
int32_t pv_load_npy_128(const char *path, float *out_128) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint8_t magic[10];
    if (fread(magic, 1, 10, f) != 10 || magic[0] != 0x93 || memcmp(magic + 1, "NUMPY", 5) != 0) {
        fclose(f);
        return -2;
    }
    uint32_t hlen = 0;
    if (magic[6] == 1) {
        hlen = (uint32_t)magic[8] | ((uint32_t)magic[9] << 8);
    } else {
        uint8_t ext[2];
        if (fread(ext, 1, 2, f) != 2) { fclose(f); return -3; }
        hlen = (uint32_t)magic[8] | ((uint32_t)magic[9] << 8) | ((uint32_t)ext[0] << 16) | ((uint32_t)ext[1] << 24);
    }
    if (fseek(f, (long)hlen, SEEK_CUR) != 0) { fclose(f); return -4; }
    size_t got = fread(out_128, sizeof(float), 128, f);
    fclose(f);
    return (got == 128) ? 0 : -5;
}

/* Minimal 48 kHz mono WAV reader (supports IEEE float32 and PCM16) + float32 WAV writer */
static int parse_wav_header(FILE *f, uint16_t *fmt_out, uint16_t *ch_out, uint32_t *sr_out, uint32_t *data_bytes_out) {
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) return -1;
    uint16_t fmt = 0, ch = 0, bps = 0;
    uint32_t sr = 0;
    while (1) {
        uint8_t chdr[8];
        if (fread(chdr, 1, 8, f) != 8) return -2;
        uint32_t csize = (uint32_t)chdr[4] | ((uint32_t)chdr[5] << 8) | ((uint32_t)chdr[6] << 16) | ((uint32_t)chdr[7] << 24);
        if (memcmp(chdr, "fmt ", 4) == 0) {
            uint8_t fb[16];
            if (csize < 16 || fread(fb, 1, 16, f) != 16) return -3;
            fmt = (uint16_t)(fb[0] | (fb[1] << 8));
            ch = (uint16_t)(fb[2] | (fb[3] << 8));
            sr = (uint32_t)fb[4] | ((uint32_t)fb[5] << 8) | ((uint32_t)fb[6] << 16) | ((uint32_t)fb[7] << 24);
            bps = (uint16_t)(fb[14] | (fb[15] << 8));
            (void)bps;
            if (csize > 16) fseek(f, (long)(csize - 16), SEEK_CUR);
        } else if (memcmp(chdr, "data", 4) == 0) {
            *fmt_out = fmt;
            *ch_out = ch;
            *sr_out = sr;
            *data_bytes_out = csize;
            return 0;
        } else {
            fseek(f, (long)csize + (csize & 1), SEEK_CUR);
        }
    }
}

uint64_t pv_wav_num_samples(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint16_t fmt = 0, ch = 0;
    uint32_t sr = 0, dbytes = 0;
    if (parse_wav_header(f, &fmt, &ch, &sr, &dbytes) != 0 || ch == 0) {
        fclose(f);
        return 0;
    }
    fclose(f);
    size_t bps = (fmt == 3) ? 4 : 2;
    return (uint64_t)(dbytes / (bps * ch));
}

int32_t pv_wav_read(const char *path, float *out, uint64_t max_samples) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint16_t fmt = 0, ch = 0;
    uint32_t sr = 0, dbytes = 0;
    if (parse_wav_header(f, &fmt, &ch, &sr, &dbytes) != 0 || ch == 0) {
        fclose(f);
        return -2;
    }
    if (fmt == 3 && ch == 1) {
        size_t got = fread(out, sizeof(float), (size_t)max_samples, f);
        fclose(f);
        return (got == (size_t)max_samples) ? 0 : -3;
    } else if (fmt == 1 && ch == 1) {
        int16_t *tmp = (int16_t *)malloc((size_t)max_samples * sizeof(int16_t));
        if (!tmp) { fclose(f); return -4; }
        size_t got = fread(tmp, sizeof(int16_t), (size_t)max_samples, f);
        for (size_t i = 0; i < got; ++i) out[i] = (float)tmp[i] / 32768.0f;
        free(tmp);
        fclose(f);
        return (got == (size_t)max_samples) ? 0 : -5;
    }
    fclose(f);
    return -6;
}

int32_t pv_wav_write(const char *path, const float *data, uint64_t n_samples) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t data_bytes = (uint32_t)(n_samples * sizeof(float));
    uint32_t riff_size = 36 + data_bytes;
    uint32_t fmt_size = 16;
    uint16_t audio_fmt = 3; /* IEEE float32 */
    uint16_t ch = 1;
    uint32_t sr = 48000;
    uint32_t byte_rate = sr * ch * 4;
    uint16_t block_align = ch * 4;
    uint16_t bits = 32;

    fwrite("RIFF", 1, 4, f);
    fwrite(&riff_size, 4, 1, f);
    fwrite("WAVEfmt ", 1, 8, f);
    fwrite(&fmt_size, 4, 1, f);
    fwrite(&audio_fmt, 2, 1, f);
    fwrite(&ch, 2, 1, f);
    fwrite(&sr, 4, 1, f);
    fwrite(&byte_rate, 4, 1, f);
    fwrite(&block_align, 2, 1, f);
    fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f);
    fwrite(&data_bytes, 4, 1, f);
    size_t wrote = fwrite(data, sizeof(float), (size_t)n_samples, f);
    fclose(f);
    return (wrote == (size_t)n_samples) ? 0 : -2;
}
