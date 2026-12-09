#include "evoann.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EA_EXPORT __declspec(dllexport)
#else
#define EA_EXPORT __attribute__((visibility("default")))
#endif

/* Mode constants exposed to Python/C ABI */
#define EA_MODE_FASTSCAN1B 0
#define EA_MODE_RABITQ4B   1

typedef struct {
    int mode;
    uint32_t n;
    uint32_t d;
    uint32_t nlist;
    int metric;
    EaFastScan1bIndex fs;
    EaRaBitQ4bIndex   rq4;
} EvoAnnHandle;

EA_EXPORT const char *evoann_version(void) {
    return "1.1.0";
}

EA_EXPORT void *evoann_create(const float *db, uint32_t n, uint32_t d,
                              uint32_t nlist, int mode, int metric,
                              int keep_raw_copy, uint64_t seed) {
    /* CWE-190 / CWE-476 / NaN-Inf hardened input validation */
    if (!db || n == 0 || d == 0 || d > UINT32_MAX - 63u) return NULL;
    if ((size_t)n > (SIZE_MAX / sizeof(float)) / (size_t)d) return NULL;
    const size_t total_elems = (size_t)n * (size_t)d;
    for (size_t i = 0; i < total_elems; ++i) {
        if (!isfinite(db[i])) return NULL;
    }

    EvoAnnHandle *h = (EvoAnnHandle *)calloc(1, sizeof(EvoAnnHandle));
    if (!h) return NULL;
    h->mode   = mode;
    h->n      = n;
    h->d      = d;
    h->nlist  = nlist;
    h->metric = metric;

    int rc;
    if (mode == EA_MODE_FASTSCAN1B) {
        rc = ea_fastscan1b_build(&h->fs, db, n, d, nlist, metric, keep_raw_copy, seed);
    } else {
        rc = ea_rabitq4b_build(&h->rq4, db, n, d, nlist, metric, seed);
    }
    if (rc != 0) {
        free(h);
        return NULL;
    }
    return h;
}

EA_EXPORT void evoann_destroy(void *handle) {
    EvoAnnHandle *h = (EvoAnnHandle *)handle;
    if (!h) return;
    if (h->mode == EA_MODE_FASTSCAN1B) ea_fastscan1b_free(&h->fs);
    else                               ea_rabitq4b_free(&h->rq4);
    free(h);
}

EA_EXPORT uint64_t evoann_index_bytes(void *handle) {
    EvoAnnHandle *h = (EvoAnnHandle *)handle;
    if (!h) return 0;
    return (h->mode == EA_MODE_FASTSCAN1B) ? (uint64_t)h->fs.index_bytes
                                           : (uint64_t)h->rq4.index_bytes;
}

EA_EXPORT uint64_t evoann_total_bytes(void *handle) {
    EvoAnnHandle *h = (EvoAnnHandle *)handle;
    if (!h) return 0;
    return (h->mode == EA_MODE_FASTSCAN1B) ? (uint64_t)h->fs.total_bytes
                                           : (uint64_t)h->rq4.index_bytes;
}

EA_EXPORT void evoann_search_batch(void *handle, const float *queries, uint32_t nq,
                                   uint32_t k, uint32_t nprobe, uint32_t rerank_top,
                                   const float *external_raw_db,
                                   uint32_t *ids_out, float *dists_out) {
    EvoAnnHandle *h = (EvoAnnHandle *)handle;
    if (!h || !queries || !ids_out || !dists_out || nq == 0 || k == 0) return;

    EaNeighbor *tmp = (EaNeighbor *)malloc((size_t)k * sizeof(EaNeighbor));
    if (!tmp) return;

    for (uint32_t qi = 0; qi < nq; ++qi) {
        const float *q = queries + (size_t)qi * h->d;
        if (h->mode == EA_MODE_FASTSCAN1B) {
            ea_fastscan1b_search(&h->fs, q, k, nprobe, rerank_top, external_raw_db, tmp);
        } else {
            ea_rabitq4b_search(&h->rq4, q, k, nprobe, external_raw_db, rerank_top, tmp);
        }
        uint32_t *id_row = ids_out + (size_t)qi * k;
        float    *ds_row = dists_out + (size_t)qi * k;
        for (uint32_t j = 0; j < k; ++j) {
            id_row[j] = tmp[j].id;
            ds_row[j] = tmp[j].dist;
        }
    }
    free(tmp);
}

EA_EXPORT void evoann_exact_batch(const float *db, uint32_t n, uint32_t d,
                                  const float *queries, uint32_t nq, uint32_t k,
                                  uint32_t *ids_out, float *dists_out) {
    if (!db || !queries || !ids_out || !dists_out || n == 0 || d == 0 || nq == 0 || k == 0) return;
    EaNeighbor *tmp = (EaNeighbor *)malloc((size_t)k * sizeof(EaNeighbor));
    if (!tmp) return;
    for (uint32_t qi = 0; qi < nq; ++qi) {
        ea_exact_topk(db, n, d, queries + (size_t)qi * d, k, tmp);
        uint32_t *id_row = ids_out + (size_t)qi * k;
        float    *ds_row = dists_out + (size_t)qi * k;
        for (uint32_t j = 0; j < k; ++j) {
            id_row[j] = tmp[j].id;
            ds_row[j] = tmp[j].dist;
        }
    }
    free(tmp);
}
