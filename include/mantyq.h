#ifndef MANTYQ_H
#define MANTYQ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define MANTYQ_API __attribute__((visibility("default")))
#else
#define MANTYQ_API
#endif

typedef enum mantyq_status {
    MANTYQ_OK                =  0,
    MANTYQ_ERR_INVALID       = -1,
    MANTYQ_ERR_OOM           = -2,
    MANTYQ_ERR_IO            = -3,
    MANTYQ_ERR_CUDA          = -4,
    MANTYQ_ERR_BUSY          = -5,
    MANTYQ_SANDBOX_TIMEOUT   = -6,
    MANTYQ_SANDBOX_FAULT     = -7,
    MANTYQ_SANDBOX_VIOLATION = -8,
    MANTYQ_ERR_EXPIRED       = -9
} mantyq_status_t;

typedef struct mantyq_engine mantyq_engine_t;

typedef struct mantyq_config {
    const char *model_dir;        /* Directory containing config.json + *.safetensors */
    const char *vmm_bin_path;     /* Optional path to mantyq-vmm or mantyq-ns binary */
    const char *guest_bin_path;   /* Optional path to minimal KVM guest boot binary */
    int32_t     device_id;        /* CUDA device ordinal (default 0) */
    uint32_t    max_batch;        /* Max concurrent decode sequences (default 16) */
    uint32_t    max_seq_len;      /* Max sequence length in KV cache (default 2048) */
    uint32_t    enable_dual_bank; /* 1 = dual VRAM weight banks for zero-stall flip */
} mantyq_config_t;

typedef struct mantyq_gen_params {
    uint32_t max_new_tokens;
    float    temperature;         /* 0.0f = exact greedy argmax */
    uint32_t top_k;               /* 0 = disabled */
    float    top_p;               /* 1.0f = disabled */
    int32_t  eos_token_id;        /* e.g. 151645 (<|im_end|>) */
    int32_t  eos_token_id_alt;    /* e.g. 151643 (<|endoftext|>) or -1 */
    uint64_t seed;
} mantyq_gen_params_t;

typedef struct mantyq_weight_slice {
    const char *name;             /* HuggingFace safetensors tensor name */
    const void *host_or_dev_ptr;  /* Host or CUDA device pointer (BF16/FP16/FP32) */
    size_t      nbytes;
    int32_t     dtype;            /* 0 = BF16, 1 = FP16, 2 = FP32 */
    int32_t     is_device_ptr;    /* 1 = CUDA device ptr, 0 = host ptr */
} mantyq_weight_slice_t;

typedef struct mantyq_sandbox_result {
    int32_t  status;              /* mantyq_status_t */
    int32_t  exit_code;
    uint32_t out_len;
    uint32_t dirty_pages;
    uint64_t exec_ns;
    uint64_t reset_ns;
    uint64_t ram_hash;
} mantyq_sandbox_result_t;

typedef struct mantyq_engine_stats {
    uint32_t active_bank;
    uint32_t policy_version;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t graph_captures;
    uint32_t graph_recaptures;
    uint64_t total_flips;
    double   last_stage_ms;
    double   last_flip_ms;
    double   last_decode_tok_s;
} mantyq_engine_stats_t;

/* Core engine lifecycle */
MANTYQ_API int  mantyq_init(const mantyq_config_t *cfg, mantyq_engine_t **out_eng);
MANTYQ_API void mantyq_destroy(mantyq_engine_t *eng);

/* Dual-bank async weight staging & atomic step-boundary bank flip */
MANTYQ_API int  mantyq_stage_weights_async(mantyq_engine_t *eng,
                                           const char *safetensors_dir,
                                           const mantyq_weight_slice_t *slices,
                                           size_t num_slices);
MANTYQ_API int  mantyq_flip_weight_bank(mantyq_engine_t *eng, double *out_flip_ms);

/* Batched inference taking exact int32_t token IDs (no internal C BPE tokenizer) */
MANTYQ_API int  mantyq_generate_batch(mantyq_engine_t *eng,
                                      const int32_t *prompt_ids,
                                      const uint32_t *prompt_lens,
                                      uint32_t batch_size,
                                      uint32_t prompt_stride,
                                      const mantyq_gen_params_t *params,
                                      int32_t *out_token_ids,
                                      uint32_t *out_gen_lens,
                                      float *out_first_logits);

/* Forward-only exact logits helper for parity verification */
MANTYQ_API int  mantyq_forward_logits(mantyq_engine_t *eng,
                                      const int32_t *token_ids,
                                      uint32_t num_tokens,
                                      float *out_logits);

/* Engine telemetry & stats */
MANTYQ_API int  mantyq_get_stats(const mantyq_engine_t *eng, mantyq_engine_stats_t *out_stats);

/* Process-isolated sandbox execution over AF_UNIX SOCK_SEQPACKET */
MANTYQ_API int  mantyq_run_sandbox(mantyq_engine_t *eng,
                                   const void *payload,
                                   size_t payload_len,
                                   uint32_t timeout_ms,
                                   uint32_t flags,
                                   void *out_buf,
                                   size_t out_cap,
                                   mantyq_sandbox_result_t *out_res);

#ifdef __cplusplus
}
#endif

#endif /* MANTYQ_H */
