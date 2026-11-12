// Lossless self-speculative decoding for looped models (Ouro): one context and one copy of the weights.
// The draft runs only the first K loops (llama_set_n_loops), the verification runs all loops.
// One sequence. Greedy by default. With OURO_TEMP > 0 every committed token is sampled from the full-loop row
// (the draft stays greedy), so the output has the same distribution as plain sampling, and with the same seed the
// same tokens, since the sampler draws once per committed token in both cases.
//
// usage: llama-ouro-spec <model.gguf> <prompts.txt> <out.jsonl>
//   prompts.txt : one prompt per line, "<id> <token> <token> ..." (token ids)
//   env OURO_GAMMA=G        draft length per round, 0 = plain greedy decoding (default 0)
//   env OURO_GAMMAS=a,b,..  run each prompt once per listed G, interleaved (overrides OURO_GAMMA)
//   env OURO_DRAFT_LOOPS=K  loops used by the draft (default 1)
//   env OURO_TRACE=1        per token: decode with K loops, then with all loops, log whether the argmax matches
//   env OURO_UBATCH=N       physical batch size (default 512)
//   env OURO_NPREDICT=N     max new tokens (default 256)
//   env OURO_FORCE_LOOPS=k  test only: prefill and plain decoding with k loops (compare with a num_loops=k GGUF)
//   env OURO_TEMP=t         sampling temperature, 0 = greedy (default 0); also OURO_TOP_K (40), OURO_TOP_P (0.95), OURO_SEED (1)
//   env OURO_DRAFT_PMIN=p   stop drafting when the K-loop top-1 prob (softmax at temp 1) is below p, 0 = off (default 0)
//   env OURO_NCTX=N         context size (default 2048); OURO_KV_Q8=1: q8_0 K/V cache with flash attention

#include "llama.h"
#include "../src/llama-ext.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int env_int(const char * name, int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

// argmax of one row of logits, ties -> lowest id; also returns the runner-up for logging
static llama_token argmax(const float * logits, int n_vocab, llama_token * id2 = nullptr, float * l1 = nullptr, float * l2 = nullptr) {
    int b1 = 0, b2 = -1;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[b1]) {
            b2 = b1; b1 = i;
        } else if (b2 < 0 || logits[i] > logits[b2]) {
            b2 = i;
        }
    }
    if (id2) { *id2 = b2; *l1 = logits[b1]; *l2 = logits[b2]; }
    return b1;
}

// softmax prob of the top token, given its logit lmax
static float top1_prob(const float * logits, int n_vocab, float lmax) {
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum += exp(logits[i] - lmax);
    }
    return (float) (1.0 / sum);
}

// decode tokens at positions pos0.., all rows output if all_out, else only the last row
static void decode(llama_context * ctx, llama_batch & batch, const std::vector<llama_token> & toks, int pos0, bool all_out) {
    batch.n_tokens = (int) toks.size();
    for (int i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = toks[i]; batch.pos[i] = pos0 + i;
        batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
        batch.logits[i] = all_out || i == batch.n_tokens - 1;
    }
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "llama_decode failed\n");
        exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.gguf> <prompts.txt> <out.jsonl>\n", argv[0]);
        return 1;
    }
    const int K = env_int("OURO_DRAFT_LOOPS", 1), trace = env_int("OURO_TRACE", 0);
    std::vector<int> gammas;
    {
        std::stringstream gs(getenv("OURO_GAMMAS") ? getenv("OURO_GAMMAS") : std::to_string(env_int("OURO_GAMMA", 0)));
        for (std::string x; std::getline(gs, x, ','); ) gammas.push_back(atoi(x.c_str()));
    }
    const int n_predict = env_int("OURO_NPREDICT", 256), force = env_int("OURO_FORCE_LOOPS", 0);
    if (force != 0 && (trace || gammas.size() != 1 || gammas[0] != 0)) {
        fprintf(stderr, "OURO_FORCE_LOOPS is only for plain decoding (gamma 0, no trace)\n");
        return 1;
    }
    if (K >= 4) {
        fprintf(stderr, "warning: OURO_DRAFT_LOOPS=%d drafts with all loops, for testing only\n", K);
    }
    const float temp = getenv("OURO_TEMP") ? atof(getenv("OURO_TEMP")) : 0.0f;
    const float pmin = getenv("OURO_DRAFT_PMIN") ? atof(getenv("OURO_DRAFT_PMIN")) : 0.0f;
    if (temp > 0.0f && trace) {
        fprintf(stderr, "OURO_TRACE is greedy only\n");
        return 1;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = env_int("OURO_NCTX", 2048); cp.n_batch = 2048; cp.n_ubatch = env_int("OURO_UBATCH", 512);
    if (env_int("OURO_KV_Q8", 0)) {
        // q8_0 K and V cache; a quantized V cache needs flash attention
        cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab), n_ctx = (int) llama_n_ctx(ctx);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch batch = llama_batch_init(2048, 0, 1);

    std::ifstream fin(argv[2]);
    FILE * fout = fopen(argv[3], "w");
    std::string line;
    while (std::getline(fin, line)) {
        std::istringstream ss(line);
        std::string id; ss >> id;
        std::vector<llama_token> prompt; llama_token t;
        while (ss >> t) prompt.push_back(t);

        for (const int G : gammas) {
            // prefill the whole prompt with all loops; its last row gives the first new token
            llama_memory_clear(mem, true);
            llama_set_n_loops(ctx, force);
            const int64_t t0 = ggml_time_us();
            decode(ctx, batch, prompt, 0, false);
            llama_synchronize(ctx); // llama_decode does not wait for the GPU
            const int64_t t1 = ggml_time_us();

            std::vector<llama_token> out; std::string text, tops, rounds_s, trace_s;
            bool done = false;
            int n_past = (int) prompt.size(), rounds = 0, accepted = 0;

            // fresh sampler per run, so every run of a prompt starts from the same seed
            llama_sampler * smpl = nullptr;
            if (temp > 0.0f) {
                smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(smpl, llama_sampler_init_top_k(env_int("OURO_TOP_K", 40)));
                llama_sampler_chain_add(smpl, llama_sampler_init_top_p(getenv("OURO_TOP_P") ? atof(getenv("OURO_TOP_P")) : 0.95f, 1));
                llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
                llama_sampler_chain_add(smpl, llama_sampler_init_dist(env_int("OURO_SEED", 1)));
            }
            // token for output row idx of the last decode: argmax, or one draw from the sampler
            auto pick = [&](int idx) {
                return smpl ? llama_sampler_sample(smpl, ctx, idx) : argmax(llama_get_logits_ith(ctx, idx), n_vocab);
            };

            // commit one token; returns true when generation must stop
            auto commit = [&](llama_token tok, const float * logits) {
                llama_token id2; float l1, l2;
                argmax(logits, n_vocab, &id2, &l1, &l2);
                char buf[256]; const int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
                out.push_back(tok);
                text.append(buf, n > 0 ? n : 0);
                tops += (tops.empty() ? "" : ",") + std::string("[") + std::to_string(tok) + "," + std::to_string(l1) + "," +
                        std::to_string(id2) + "," + std::to_string(l2) + "]";
                return llama_vocab_is_eog(vocab, tok) || (int) out.size() >= n_predict || text.find("\n\nQuestion:") != std::string::npos;
            };

            llama_token id_last = pick(-1);
            done = commit(id_last, llama_get_logits_ith(ctx, -1));

            while (!done) {
                const int n_left = n_predict - (int) out.size();
                const int g = std::max(0, std::min({G, n_ctx - n_past - 1, n_left - 1}));
                if (trace) {
                    // K-loop prediction, then remove it and decode the same token with all loops
                    llama_set_n_loops(ctx, K);
                    decode(ctx, batch, {id_last}, n_past, false);
                    const llama_token tk = argmax(llama_get_logits_ith(ctx, -1), n_vocab);
                    llama_memory_seq_rm(mem, 0, n_past, -1);
                    llama_set_n_loops(ctx, 0);
                    decode(ctx, batch, {id_last}, n_past, false);
                    const llama_token t4 = argmax(llama_get_logits_ith(ctx, -1), n_vocab);
                    trace_s += (trace_s.empty() ? "" : ",") + std::to_string(tk == t4 ? 1 : 0);
                    n_past += 1; id_last = t4;
                    done = commit(t4, llama_get_logits_ith(ctx, -1));
                } else if (g == 0) {
                    // plain step with all loops
                    decode(ctx, batch, {id_last}, n_past, false);
                    n_past += 1;
                    id_last = pick(-1);
                    done = commit(id_last, llama_get_logits_ith(ctx, -1));
                } else {
                    // draft up to g tokens with K loops, one at a time; stop early when the top-1 prob is below pmin
                    llama_set_n_loops(ctx, K);
                    std::vector<llama_token> draft;
                    llama_token cur = id_last;
                    for (int j = 0; j < g; ++j) {
                        decode(ctx, batch, {cur}, n_past + j, false);
                        const float * lg = llama_get_logits_ith(ctx, -1);
                        cur = argmax(lg, n_vocab);
                        if (pmin > 0.0f && top1_prob(lg, n_vocab, lg[cur]) < pmin) {
                            break;
                        }
                        draft.push_back(cur);
                    }
                    const int gd = (int) draft.size();
                    // drop the draft KV, then verify [id_last, d1..dg] in one batch with all loops
                    llama_memory_seq_rm(mem, 0, n_past, -1);
                    llama_set_n_loops(ctx, 0);
                    std::vector<llama_token> vb = {id_last};
                    vb.insert(vb.end(), draft.begin(), draft.end());
                    decode(ctx, batch, vb, n_past, true);
                    // row a gives the full model's token after id_last, d1..da: keep the drafts while it agrees,
                    // the first token that differs (or the one after all g drafts) is the bonus
                    int a = 0;
                    llama_token bonus = pick(0);
                    while (a < gd && bonus == draft[a] && !done) {
                        done = commit(bonus, llama_get_logits_ith(ctx, a));
                        a++;
                        if (!done) bonus = pick(a);
                    }
                    if (!done) done = commit(bonus, llama_get_logits_ith(ctx, a));
                    // keep KV for id_last, d1..da; the rows after them belong to rejected drafts
                    llama_memory_seq_rm(mem, 0, n_past + a + 1, -1);
                    n_past += a + 1; id_last = bonus;
                    rounds++; accepted += a;
                    rounds_s += (rounds_s.empty() ? "" : ",") + std::string("[") + std::to_string(gd) + "," + std::to_string(a) + "]";
                }
                if (llama_memory_seq_pos_max(mem, 0) != n_past - 1) {
                    fprintf(stderr, "KV position mismatch: pos_max %d, n_past %d\n", (int) llama_memory_seq_pos_max(mem, 0), n_past);
                    return 1;
                }
            }
            const int64_t t2 = ggml_time_us();
            if (smpl) {
                llama_sampler_free(smpl);
            }

            std::string toks;
            for (size_t i = 0; i < out.size(); ++i) toks += (i ? "," : "") + std::to_string(out[i]);
            fprintf(fout, "{\"id\":\"%s\",\"gamma\":%d,\"n_gen\":%zu,\"prefill_us\":%lld,\"decode_us\":%lld,\"rounds\":%d,\"accepted\":%d,"
                          "\"tokens\":[%s],\"round_ga\":[%s],\"trace_m\":[%s],\"top2\":[%s]}\n",
                    id.c_str(), G, out.size(), (long long) (t1 - t0), (long long) (t2 - t1), rounds, accepted,
                    toks.c_str(), rounds_s.c_str(), trace_s.c_str(), tops.c_str());
            fflush(fout);
            fprintf(stderr, "%s G=%d: %zu tokens, %.1f tok/s, rounds %d, accepted %d\n", id.c_str(), G, out.size(), out.size() / ((t2 - t1) / 1e6), rounds, accepted);
        }
    }
    fclose(fout);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
