// llama_kl_project.cpp - Exact full-vocab FP32/FP64 log-softmax projection for llama.cpp GGUFs.
//
// Build against an existing llama.cpp build directory (e.g. /content/qwen4-deploy/llama.cpp):
//   g++ -O3 -std=c++17 -fopenmp llama_kl_project.cpp \
//     -I<llama_src>/include -I<llama_src>/ggml/include \
//     -L<llama_build>/bin -Wl,-rpath,<llama_build>/bin -lllama -lggml -o llama_kl_project
//
// Usage:
//   ./llama_kl_project <model.gguf> <req.bin> <out.bin> [ngl=99] [ubatch=512]
//
// Input req.bin (little-endian):
//   int32 n_seqs
//   for each seq:
//     int32 n_toks, int32 toks[n_toks]
//     int32 n_rows
//     for each row (sorted ascending by pos):
//       int32 pos, int32 target_id, int32 k, int32 ref_ids[k]
//
// Output out.bin (little-endian, exact row order matching req.bin):
//   for each row:
//     float32 lp[k]        (full-vocab log-prob at each ref_id)
//     float32 leftover     (max(0, 1 - sum_{j<k} exp(lp[j])))
//     float32 target_lp    (full-vocab log-prob at target_id)
//     int32   top5[5]      (exact top-5 vocab token IDs by descending logit)

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

struct RowReq {
    int32_t pos = 0;
    int32_t target_id = 0;
    std::vector<int32_t> ids;
};

struct SeqReq {
    std::vector<int32_t> toks;
    std::vector<RowReq> rows;
};

struct RowOut {
    std::vector<float> lp;
    float leftover = 0.0f;
    float target_lp = -30.0f;
    int32_t top5[5] = {-1, -1, -1, -1, -1};
};

static void read_exact(FILE * f, void * buf, size_t nbytes) {
    if (nbytes == 0) return;
    if (fread(buf, 1, nbytes, f) != nbytes) {
        fprintf(stderr, "llama_kl_project: unexpected EOF reading req.bin\n");
        std::exit(2);
    }
}

static void write_exact(FILE * f, const void * buf, size_t nbytes) {
    if (nbytes == 0) return;
    if (fwrite(buf, 1, nbytes, f) != nbytes) {
        fprintf(stderr, "llama_kl_project: write error on out.bin\n");
        std::exit(3);
    }
}

static void project_row(const float * logits, int n_vocab, const RowReq & r, RowOut & out) {
    // 1. Find exact top-5 token IDs and max logit in a single linear pass
    float top_val[5];
    int32_t top_id[5];
    for (int j = 0; j < 5; ++j) {
        top_val[j] = -std::numeric_limits<float>::infinity();
        top_id[j] = -1;
    }
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v > top_val[4]) {
            int pos = 4;
            while (pos > 0 && v > top_val[pos - 1]) {
                top_val[pos] = top_val[pos - 1];
                top_id[pos] = top_id[pos - 1];
                --pos;
            }
            top_val[pos] = v;
            top_id[pos] = i;
        }
    }
    const double mx = static_cast<double>(top_val[0]);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i]) - mx);
    }
    const double lse = mx + std::log(sum_exp);

    out.lp.resize(r.ids.size());
    double sum_p = 0.0;
    for (size_t j = 0; j < r.ids.size(); ++j) {
        const int32_t tid = r.ids[j];
        const double l = (tid >= 0 && tid < n_vocab) ? (static_cast<double>(logits[tid]) - lse) : -80.0;
        out.lp[j] = static_cast<float>(l);
        sum_p += std::exp(l);
    }
    out.leftover = static_cast<float>(std::max(0.0, 1.0 - sum_p));
    out.target_lp = (r.target_id >= 0 && r.target_id < n_vocab)
        ? static_cast<float>(static_cast<double>(logits[r.target_id]) - lse)
        : -80.0f;
    for (int j = 0; j < 5; ++j) {
        out.top5[j] = top_id[j];
    }
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <model.gguf> <req.bin> <out.bin> [ngl=99] [ubatch=2048]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * req_path = argv[2];
    const char * out_path = argv[3];
    const int ngl = (argc >= 5) ? std::atoi(argv[4]) : 99;
    const int ubatch = (argc >= 6) ? std::atoi(argv[5]) : 512;

    FILE * fin = fopen(req_path, "rb");
    if (!fin) {
        fprintf(stderr, "llama_kl_project: cannot open %s\n", req_path);
        return 1;
    }
    int32_t n_seqs = 0;
    read_exact(fin, &n_seqs, 4);
    std::vector<SeqReq> seqs(static_cast<size_t>(n_seqs));
    int max_len = 512;
    size_t total_rows = 0;
    for (int32_t s = 0; s < n_seqs; ++s) {
        int32_t n_toks = 0;
        read_exact(fin, &n_toks, 4);
        seqs[s].toks.resize(static_cast<size_t>(n_toks));
        read_exact(fin, seqs[s].toks.data(), 4 * static_cast<size_t>(n_toks));
        if (n_toks > max_len) max_len = n_toks;
        int32_t n_rows = 0;
        read_exact(fin, &n_rows, 4);
        seqs[s].rows.resize(static_cast<size_t>(n_rows));
        total_rows += static_cast<size_t>(n_rows);
        for (int32_t r = 0; r < n_rows; ++r) {
            int32_t k = 0;
            read_exact(fin, &seqs[s].rows[r].pos, 4);
            read_exact(fin, &seqs[s].rows[r].target_id, 4);
            read_exact(fin, &k, 4);
            seqs[s].rows[r].ids.resize(static_cast<size_t>(k));
            read_exact(fin, seqs[s].rows[r].ids.data(), 4 * static_cast<size_t>(k));
        }
    }
    fclose(fin);

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "llama_kl_project: failed to load model %s\n", model_path);
        return 1;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(std::max(max_len + 64, 2048));
    cparams.n_batch = static_cast<uint32_t>(ubatch);
    cparams.n_ubatch = static_cast<uint32_t>(ubatch);
    cparams.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "llama_kl_project: failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch batch = llama_batch_init(ubatch, 0, 1);

    FILE * fout = fopen(out_path, "wb");
    if (!fout) {
        fprintf(stderr, "llama_kl_project: cannot open output %s\n", out_path);
        return 1;
    }

    size_t done_rows = 0;
    for (size_t si = 0; si < seqs.size(); ++si) {
        const auto & s = seqs[si];
        llama_memory_clear(llama_get_memory(ctx), true);
        const int n_toks = static_cast<int>(s.toks.size());
        size_t ri = 0;
        for (int st = 0; st < n_toks; st += ubatch) {
            const int len = std::min(ubatch, n_toks - st);
            batch.n_tokens = len;
            for (int j = 0; j < len; ++j) {
                batch.token[j] = s.toks[static_cast<size_t>(st + j)];
                batch.pos[j] = st + j;
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j] = 1;
            }
            if (llama_decode(ctx, batch) != 0) {
                fprintf(stderr, "llama_kl_project: llama_decode failed at seq %zu offset %d\n", si, st);
                return 4;
            }
            const size_t r0 = ri;
            while (ri < s.rows.size() && s.rows[ri].pos < st + len) {
                ++ri;
            }
            const size_t nr = ri - r0;
            std::vector<RowOut> outs(nr);
            #pragma omp parallel for schedule(dynamic, 1)
            for (long q = 0; q < static_cast<long>(nr); ++q) {
                const auto & r = s.rows[r0 + static_cast<size_t>(q)];
                const float * lg = llama_get_logits_ith(ctx, r.pos - st);
                project_row(lg, n_vocab, r, outs[static_cast<size_t>(q)]);
            }
            for (size_t q = 0; q < nr; ++q) {
                write_exact(fout, outs[q].lp.data(), 4 * outs[q].lp.size());
                write_exact(fout, &outs[q].leftover, 4);
                write_exact(fout, &outs[q].target_lp, 4);
                write_exact(fout, outs[q].top5, 4 * 5);
            }
            done_rows += nr;
        }
        if ((si + 1) % 10 == 0 || si + 1 == seqs.size()) {
            fprintf(stderr, "[llama_kl_project] seq %zu/%zu rows %zu/%zu\n", si + 1, seqs.size(), done_rows, total_rows);
        }
    }

    fclose(fout);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
