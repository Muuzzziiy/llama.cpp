#!/usr/bin/env python3
"""Compare self-speculative decoding with plain decoding on an Ouro GGUF, in one command.

Tokenizes each question with llama-tokenize, runs llama-ouro-spec once with plain decoding (G = 0) and once
with self-speculative decoding (G = --gamma) on the same prompts, then prints the speed of both and whether
the generated tokens are the same.

    python3 examples/ouro-spec/compare.py -m ouro-2.6b-f16.gguf

Needs the two binaries (llama-tokenize, llama-ouro-spec), e.g.
    cmake --build build --config Release -j --target llama-tokenize llama-ouro-spec
Python 3.8+, standard library only. Prompts are zero-shot "Question: ...\\nAnswer:"; the default
questions.txt holds 10 questions from the GSM8K test set (MIT license). Other OURO_* environment variables
(OURO_TEMP, OURO_UBATCH, OURO_KV_Q8, ...) are passed through to llama-ouro-spec.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def tokenize(tok_bin, model, text):
    r = subprocess.run([tok_bin, '-m', model, '-p', text, '--ids', '--no-bos', '--no-escape', '--log-disable'],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith('[')]
    if r.returncode != 0 or not lines:
        sys.exit(f'llama-tokenize failed (exit {r.returncode}):\n{r.stderr[-2000:]}')
    return json.loads(lines[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-m', '--model', required=True, help='Ouro GGUF')
    ap.add_argument('--bin', default=os.path.join(HERE, '..', '..', 'build', 'bin'), help='folder with the binaries')
    ap.add_argument('--prompts', default=os.path.join(HERE, 'questions.txt'), help='one question per line')
    ap.add_argument('--n', type=int, default=0, help='use only the first N questions (0 = all)')
    ap.add_argument('--gamma', type=int, default=7, help='draft length per round')
    ap.add_argument('--draft-loops', type=int, default=1, help='loops used by the draft')
    ap.add_argument('--n-predict', type=int, default=128, help='max new tokens per question')
    ap.add_argument('--out', default='', help='keep the raw jsonl here (default: a temp file)')
    a = ap.parse_args()

    exe = '.exe' if os.name == 'nt' else ''
    tok_bin = os.path.join(a.bin, 'llama-tokenize' + exe)
    spec_bin = os.path.join(a.bin, 'llama-ouro-spec' + exe)
    for b in (tok_bin, spec_bin):
        if not os.path.isfile(b):
            sys.exit(f'not found: {b} (build it, or pass --bin)')

    with open(a.prompts, encoding='utf-8') as f:
        questions = [l.strip() for l in f if l.strip()]
    if a.n > 0:
        questions = questions[:a.n]

    work = tempfile.mkdtemp(prefix='ouro-spec-')
    ids_path = os.path.join(work, 'prompts_ids.txt')
    with open(ids_path, 'w') as f:
        for i, q in enumerate(questions):
            ids = tokenize(tok_bin, a.model, f'Question: {q}\nAnswer:')
            f.write(f'{i} ' + ' '.join(map(str, ids)) + '\n')

    out_path = a.out or os.path.join(work, 'out.jsonl')
    env = dict(os.environ, OURO_GAMMAS=f'0,{a.gamma}', OURO_DRAFT_LOOPS=str(a.draft_loops),
               OURO_NPREDICT=str(a.n_predict))
    print(f'running {len(questions)} questions, G = 0 and G = {a.gamma}, draft loops = {a.draft_loops} ...', flush=True)
    log_path = os.path.join(work, 'ouro-spec.log')
    with open(log_path, 'w') as log:
        r = subprocess.run([spec_bin, a.model, ids_path, out_path], env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f'llama-ouro-spec failed (exit {r.returncode}), see {log_path}')

    rows = [json.loads(l) for l in open(out_path)]
    by = {0: {}, a.gamma: {}}
    for row in rows:
        by[row['gamma']][row['id']] = row

    def speed(g):
        n = sum(r['n_gen'] for r in by[g].values())
        us = sum(r['decode_us'] for r in by[g].values())
        return n, n / (us / 1e6) if us else 0.0

    n0, s0 = speed(0)
    ng, sg = speed(a.gamma)
    same = sum(by[0][i]['tokens'] == by[a.gamma][i]['tokens'] for i in by[0] if i in by[a.gamma])
    rounds = sum(r['rounds'] for r in by[a.gamma].values())
    accepted = sum(r['accepted'] for r in by[a.gamma].values())
    drafted = sum(sum(x[0] for x in r['round_ga']) for r in by[a.gamma].values())

    print()
    print(f'plain decoding        : {n0} tokens, {s0:.2f} tok/s')
    print(f"{'self-spec (G = %d)' % a.gamma:<22}: {ng} tokens, {sg:.2f} tok/s")
    print(f'speedup               : {sg / s0:.2f}x' if s0 else 'speedup               : n/a')
    print(f'same tokens as plain  : {same}/{len(by[0])} questions')
    if rounds:
        print(f'tokens per round      : {ng / rounds:.2f}   draft acceptance {accepted / max(drafted, 1):.0%}')
    if same < len(by[0]):
        print('note: a few differences can come from batched vs single-row kernels on near-ties;'
              ' OURO_UBATCH=1 checks bit-exact equality (slow prefill)')
    print(f'raw output: {out_path}   log: {log_path}')


if __name__ == '__main__':
    main()
