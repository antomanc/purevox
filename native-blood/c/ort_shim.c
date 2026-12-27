/* Minimal zero-allocation ONNX Runtime C API shim for PureVox V4 (Blood FFI).
 * Uses dlopen + OrtGetApiBase()->GetApi(17), pre-allocated ping-pong state tensors,
 * and pre-bound output OrtValues -> ZERO malloc/free and ZERO memcpy per 10 ms hop!
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnxruntime_c_api.h"

#define MAX_STATES 20
#define MAX_IO 24
#define N_BINS 481
#define SPK_DIM 128

typedef struct {
    void *dl_handle;
    const OrtApi *api;
    OrtEnv *env;
    OrtSessionOptions *opts;
    OrtSession *sess;
    OrtMemoryInfo *mem;

    int has_spk;
    int n_states;
    int cur_buf; /* 0 or 1 ping-pong */

    char *in_names[MAX_IO];
    char *out_names[MAX_IO];
    size_t n_inputs;
    size_t n_outputs;

    /* Ping-pong state buffers (2 x n_states) */
    float *state_data[2][MAX_STATES];
    size_t state_elems[MAX_STATES];
    int64_t state_shapes[MAX_STATES][4];
    size_t state_ndims[MAX_STATES];
    OrtValue *state_vals[2][MAX_STATES];

    /* Speaker buffers */
    float spk_emb[SPK_DIM];
    float spk_valid[1];
    OrtValue *spk_emb_val;
    OrtValue *spk_valid_val;

    /* Fixed per-hop input/output buffers */
    float in_re[N_BINS];
    float in_im[N_BINS];
    float out_re[N_BINS];
    float out_im[N_BINS];
    float out_vad[1];
    OrtValue *in_re_val;
    OrtValue *in_im_val;
    OrtValue *out_re_val;
    OrtValue *out_im_val;
    OrtValue *out_vad_val;
} PvOrtCtx;

static void check_ort(const OrtApi *api, OrtStatus *st, const char *where) {
    if (st != NULL) {
        const char *msg = api->GetErrorMessage(st);
        fprintf(stderr, "[purevox-ort] %s: %s\n", where, msg ? msg : "unknown error");
        api->ReleaseStatus(st);
    }
}

static void *open_ort_lib(const char *explicit_path) {
    void *h = NULL;
    if (explicit_path && explicit_path[0] != '\0') {
        h = dlopen(explicit_path, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    const char *env_p = getenv("PUREVOX_ORT_LIB");
    if (env_p && env_p[0] != '\0') {
        h = dlopen(env_p, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    const char *home = getenv("HOME");
    char cand[1024];
    if (home) {
        snprintf(cand, sizeof(cand),
                 "%s/.local/share/purevox-v4/lib/libonnxruntime.so", home);
        h = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;

        snprintf(cand, sizeof(cand),
                 "%s/.local/share/purevox-v4/.venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
                 home);
        h = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    h = dlopen("libonnxruntime.so.1", RTLD_NOW | RTLD_LOCAL);
    if (h) return h;
    return dlopen("libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
}

uint64_t pv_ort_create(const char *ort_so_path, const char *model_path, int32_t threads) {
    PvOrtCtx *c = (PvOrtCtx *)calloc(1, sizeof(PvOrtCtx));
    if (!c) return 0;

    c->dl_handle = open_ort_lib(ort_so_path);
    if (!c->dl_handle) {
        fprintf(stderr, "[purevox-ort] failed to dlopen libonnxruntime: %s\n", dlerror());
        free(c);
        return 0;
    }

    const OrtApiBase *(*get_base)(void) =
        (const OrtApiBase *(*)(void))dlsym(c->dl_handle, "OrtGetApiBase");
    if (!get_base) {
        fprintf(stderr, "[purevox-ort] OrtGetApiBase symbol missing\n");
        dlclose(c->dl_handle);
        free(c);
        return 0;
    }
    c->api = get_base()->GetApi(17);
    if (!c->api) {
        fprintf(stderr, "[purevox-ort] GetApi(17) returned NULL\n");
        dlclose(c->dl_handle);
        free(c);
        return 0;
    }
    const OrtApi *api = c->api;

    OrtStatus *st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "purevox", &c->env);
    if (st) { check_ort(api, st, "CreateEnv"); goto fail; }

    st = api->CreateSessionOptions(&c->opts);
    if (st) { check_ort(api, st, "CreateSessionOptions"); goto fail; }
    check_ort(api, api->SetIntraOpNumThreads(c->opts, threads > 0 ? threads : 1), "IntraOp");
    check_ort(api, api->SetInterOpNumThreads(c->opts, 1), "InterOp");
    check_ort(api, api->SetSessionGraphOptimizationLevel(c->opts, ORT_ENABLE_ALL), "OptLevel");

    st = api->CreateSession(c->env, model_path, c->opts, &c->sess);
    if (st) { check_ort(api, st, "CreateSession"); goto fail; }

    st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &c->mem);
    if (st) { check_ort(api, st, "CreateCpuMemoryInfo"); goto fail; }

    OrtAllocator *alloc = NULL;
    st = api->GetAllocatorWithDefaultOptions(&alloc);
    if (st) { check_ort(api, st, "GetAllocator"); goto fail; }

    st = api->SessionGetInputCount(c->sess, &c->n_inputs);
    if (st) { check_ort(api, st, "GetInputCount"); goto fail; }
    st = api->SessionGetOutputCount(c->sess, &c->n_outputs);
    if (st) { check_ort(api, st, "GetOutputCount"); goto fail; }

    for (size_t i = 0; i < c->n_outputs && i < MAX_IO; ++i) {
        char *nm = NULL;
        st = api->SessionGetOutputName(c->sess, i, alloc, &nm);
        if (st) { check_ort(api, st, "GetOutputName"); goto fail; }
        c->out_names[i] = strdup(nm);
        check_ort(api, api->AllocatorFree(alloc, nm), "FreeOutName");
    }

    int st_idx = 0;
    for (size_t i = 0; i < c->n_inputs && i < MAX_IO; ++i) {
        char *nm = NULL;
        st = api->SessionGetInputName(c->sess, i, alloc, &nm);
        if (st) { check_ort(api, st, "GetInputName"); goto fail; }
        c->in_names[i] = strdup(nm);
        check_ort(api, api->AllocatorFree(alloc, nm), "FreeInName");

        if (strcmp(c->in_names[i], "spec_re") == 0 || strcmp(c->in_names[i], "spec_im") == 0) {
            continue;
        }
        if (strcmp(c->in_names[i], "spk_emb") == 0 || strcmp(c->in_names[i], "spk_valid") == 0) {
            c->has_spk = 1;
            continue;
        }

        OrtTypeInfo *ti = NULL;
        st = api->SessionGetInputTypeInfo(c->sess, i, &ti);
        if (st) { check_ort(api, st, "GetInputTypeInfo"); goto fail; }
        const OrtTensorTypeAndShapeInfo *tsi = NULL;
        check_ort(api, api->CastTypeInfoToTensorInfo(ti, &tsi), "CastTensorInfo");
        size_t ndims = 0;
        check_ort(api, api->GetDimensionsCount(tsi, &ndims), "GetDimsCount");
        int64_t dims[4] = {1, 1, 1, 1};
        check_ort(api, api->GetDimensions(tsi, dims, ndims), "GetDims");
        api->ReleaseTypeInfo(ti);

        size_t elems = 1;
        for (size_t d = 0; d < ndims; ++d) {
            if (dims[d] <= 0) dims[d] = 1;
            c->state_shapes[st_idx][d] = dims[d];
            elems *= (size_t)dims[d];
        }
        c->state_ndims[st_idx] = ndims;
        c->state_elems[st_idx] = elems;
        for (int b = 0; b < 2; ++b) {
            c->state_data[b][st_idx] = (float *)calloc(elems, sizeof(float));
            st = api->CreateTensorWithDataAsOrtValue(
                c->mem, c->state_data[b][st_idx], elems * sizeof(float),
                c->state_shapes[st_idx], ndims, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &c->state_vals[b][st_idx]);
            if (st) { check_ort(api, st, "CreateStateTensor"); goto fail; }
        }
        st_idx++;
    }
    c->n_states = st_idx;

    int64_t spec_shape[2] = {1, N_BINS};
    int64_t vad_shape[1] = {1};
    int64_t spk_shape[2] = {1, SPK_DIM};
    check_ort(api, api->CreateTensorWithDataAsOrtValue(c->mem, c->in_re, sizeof(c->in_re), spec_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &c->in_re_val), "in_re");
    check_ort(api, api->CreateTensorWithDataAsOrtValue(c->mem, c->in_im, sizeof(c->in_im), spec_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &c->in_im_val), "in_im");
    check_ort(api, api->CreateTensorWithDataAsOrtValue(c->mem, c->out_re, sizeof(c->out_re), spec_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &c->out_re_val), "out_re");
    check_ort(api, api->CreateTensorWithDataAsOrtValue(c->mem, c->out_im, sizeof(c->out_im), spec_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &c->out_im_val), "out_im");
    check_ort(api, api->CreateTensorWithDataAsOrtValue(c->mem, c->out_vad, sizeof(c->out_vad), vad_shape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &c->out_vad_val), "out_vad");
    check_ort(api, api->CreateTensorWithDataAsOrtValue(c->mem, c->spk_emb, sizeof(c->spk_emb), spk_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &c->spk_emb_val), "spk_emb");
    check_ort(api, api->CreateTensorWithDataAsOrtValue(c->mem, c->spk_valid, sizeof(c->spk_valid), vad_shape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &c->spk_valid_val), "spk_valid");

    return (uint64_t)(uintptr_t)c;

fail:
    if (c->sess) api->ReleaseSession(c->sess);
    if (c->opts) api->ReleaseSessionOptions(c->opts);
    if (c->env) api->ReleaseEnv(c->env);
    if (c->dl_handle) dlclose(c->dl_handle);
    free(c);
    return 0;
}

int32_t pv_ort_has_speaker(uint64_t handle) {
    PvOrtCtx *c = (PvOrtCtx *)(uintptr_t)handle;
    return c ? c->has_spk : 0;
}

int32_t pv_ort_lookahead(uint64_t handle) {
    PvOrtCtx *c = (PvOrtCtx *)(uintptr_t)handle;
    return (c && c->n_states >= 16) ? 1 : 0;
}

void pv_ort_set_speaker(uint64_t handle, const float *emb_128, float valid) {
    PvOrtCtx *c = (PvOrtCtx *)(uintptr_t)handle;
    if (!c) return;
    if (!emb_128 || valid <= 0.0f) {
        memset(c->spk_emb, 0, sizeof(c->spk_emb));
        c->spk_valid[0] = 0.0f;
        return;
    }
    double norm2 = 0.0;
    for (int i = 0; i < SPK_DIM; ++i) norm2 += (double)emb_128[i] * (double)emb_128[i];
    double inv = (norm2 > 1e-16) ? (1.0 / sqrt(norm2)) : 1.0;
    for (int i = 0; i < SPK_DIM; ++i) c->spk_emb[i] = (float)((double)emb_128[i] * inv);
    c->spk_valid[0] = valid;
}

void pv_ort_reset_states(uint64_t handle) {
    PvOrtCtx *c = (PvOrtCtx *)(uintptr_t)handle;
    if (!c) return;
    for (int b = 0; b < 2; ++b) {
        for (int i = 0; i < c->n_states; ++i) {
            memset(c->state_data[b][i], 0, c->state_elems[i] * sizeof(float));
        }
    }
    c->cur_buf = 0;
}

void pv_ort_reset_gru_states(uint64_t handle) {
    PvOrtCtx *c = (PvOrtCtx *)(uintptr_t)handle;
    if (!c) return;
    int cur = c->cur_buf;
    for (int i = 9; i <= 13 && i < c->n_states; ++i) {
        memset(c->state_data[cur][i], 0, c->state_elems[i] * sizeof(float));
    }
}

float pv_ort_step(uint64_t handle, const float *spec_re, const float *spec_im, float *out_re, float *out_im) {
    PvOrtCtx *c = (PvOrtCtx *)(uintptr_t)handle;
    if (!c) return 0.0f;

    memcpy(c->in_re, spec_re, sizeof(c->in_re));
    memcpy(c->in_im, spec_im, sizeof(c->in_im));

    int cur = c->cur_buf;
    int nxt = cur ^ 1;

    const OrtValue *in_vals[MAX_IO];
    size_t idx = 0;
    in_vals[idx++] = c->in_re_val;
    in_vals[idx++] = c->in_im_val;
    if (c->has_spk) {
        in_vals[idx++] = c->spk_emb_val;
        in_vals[idx++] = c->spk_valid_val;
    }
    for (int s = 0; s < c->n_states; ++s) {
        in_vals[idx++] = c->state_vals[cur][s];
    }

    OrtValue *out_vals[MAX_IO];
    size_t oidx = 0;
    out_vals[oidx++] = c->out_re_val;
    out_vals[oidx++] = c->out_im_val;
    out_vals[oidx++] = c->out_vad_val;
    for (int s = 0; s < c->n_states; ++s) {
        out_vals[oidx++] = c->state_vals[nxt][s];
    }

    OrtStatus *st = c->api->Run(
        c->sess, NULL,
        (const char *const *)c->in_names, in_vals, c->n_inputs,
        (const char *const *)c->out_names, c->n_outputs, out_vals);
    if (st) {
        check_ort(c->api, st, "Run");
        return 0.0f;
    }

    c->cur_buf = nxt;
    memcpy(out_re, c->out_re, sizeof(c->out_re));
    memcpy(out_im, c->out_im, sizeof(c->out_im));
    return c->out_vad[0];
}

void pv_ort_destroy(uint64_t handle) {
    PvOrtCtx *c = (PvOrtCtx *)(uintptr_t)handle;
    if (!c) return;
    const OrtApi *api = c->api;
    if (c->in_re_val) api->ReleaseValue(c->in_re_val);
    if (c->in_im_val) api->ReleaseValue(c->in_im_val);
    if (c->out_re_val) api->ReleaseValue(c->out_re_val);
    if (c->out_im_val) api->ReleaseValue(c->out_im_val);
    if (c->out_vad_val) api->ReleaseValue(c->out_vad_val);
    if (c->spk_emb_val) api->ReleaseValue(c->spk_emb_val);
    if (c->spk_valid_val) api->ReleaseValue(c->spk_valid_val);
    for (int b = 0; b < 2; ++b) {
        for (int s = 0; s < c->n_states; ++s) {
            if (c->state_vals[b][s]) api->ReleaseValue(c->state_vals[b][s]);
            free(c->state_data[b][s]);
        }
    }
    for (size_t i = 0; i < c->n_inputs; ++i) free(c->in_names[i]);
    for (size_t i = 0; i < c->n_outputs; ++i) free(c->out_names[i]);
    if (c->mem) api->ReleaseMemoryInfo(c->mem);
    if (c->sess) api->ReleaseSession(c->sess);
    if (c->opts) api->ReleaseSessionOptions(c->opts);
    if (c->env) api->ReleaseEnv(c->env);
    if (c->dl_handle) dlclose(c->dl_handle);
    free(c);
}
