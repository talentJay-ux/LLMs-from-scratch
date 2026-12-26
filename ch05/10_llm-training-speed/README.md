# PyTorch Performance Tips for Faster LLM Training



Note that the book is written for education purposes, meaning the original code is kept purposefully simple. This is to aid readability and ensure compatibility across different hardware, including CPUs and GPUs. However, you might be curious about some more advanced PyTorch and GPU features to make the LLM training more performant.

This folder contains three code files that demonstrate performance optimizations for the LLM and the training function introduced in Chapter 5:

1. [`00_orig.py`](00_orig.py): The original Chapter 5 code for CPU and single-GPU training.  
   ➤ Run via: `python 00_orig.py`

2. [`01_opt_single_gpu.py`](01_opt_single_gpu.py): An optimized version for single-GPU training.  
   ➤ Run via: `python 01_opt_single_gpu.py`

3. [`02_opt_multi_gpu_ddp.py`](02_opt_multi_gpu_ddp.py): An optimized version for multi-GPU training using Distributed Data Parallel (DDP).  
   ➤ Run via: `torchrun --nproc_per_node=4 02_opt_multi_gpu_ddp.py`  
   (**Note:** To keep the changes minimal compared to `01_opt_single_gpu.py`, this script supports multi-processing only via `torchrun` as shown above. This means multi-GPU support is **not** supported via `python 02_opt_multi_gpu_ddp.py`)

**Note that these modifications take the training speed from 12,525 tokens per second (single A100) to 142,156 tokens per second (single A100) and 419,259 tokens per second (4x A100s).**

I plan to expand on the differences in a more detailed write-up sometime in the future. For now, the easiest way to see what improvements have been added to the code is to open the files in Visual Studio Code and look at the differences via the "Compare Selected" feature.

![VS compare](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/llm-training-speed/vs-code-compare.png)

![PyTorch Tips](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/pytorch-tips/pytorch-tips.webp?1)


&nbsp;
## Local FineWeb training and architecture experiments

[03_train_from_scratch.py](03_train_from_scratch.py) trains one decoder from random weights.
Use distinct run directories for each architecture. All three use GPT-2 token IDs, untied
embeddings, a 1,024-token context, width 768 and 131,072 tokens per optimizer update by default.

| Model | Parameters | Layers executed per token |
| --- | ---: | --- |
| `gpt` (default) | 163,081,728 | 12 independent blocks, learned positions, LayerNorm and GELU |
| `modern` | 163,400,448 | 12 independent blocks, RoPE, RMSNorm, 12 query heads and 4 KV heads, SwiGLU with width 2,432 |
| `loop` | 134,689,536 | 2 initial blocks, the same 4 middle blocks twice, 2 final blocks |

The loop has eight distinct blocks and twelve executions. Gradients flow through both passes.
The plain implementation uses PyTorch SDPA and packed projections. On BF16 CUDA, `--fused`
enables Liger kernels for RMSNorm, rotary embeddings, packed SwiGLU and cross entropy.
Adding `--fused-output` computes the vocabulary projection and cross entropy in chunks
during training. Validation and generation still return full logits. Kernel choices do
not change checkpoint tensor names. Switching kernels can change BF16 rounding.

Run from this directory with PyTorch 2.10, numpy, pyarrow, tiktoken and tensorboard installed.
The download option also needs huggingface_hub. Set DATA to a directory with prepared
shards to reuse it and omit the download command.

```bash
DATA=~/fineweb
python fineweb_dataloader.py --data "$DATA" --download
# Optional for the fused CUDA path
python -m pip install liger-kernel==0.8.7
python 03_train_from_scratch.py --model modern --fused --fused-output --batch-size 8 --data "$DATA" --run ~/modern --stop-after 500
python 03_train_from_scratch.py --model modern --fused --fused-output --batch-size 8 --data "$DATA" --run ~/modern --resume
```

The default schedule warms up for 2,861 updates, then decays from 0.0003 to 0.00003
at step 30,000 (3,932,160,000 tokens). A pilot keeps this schedule. Checkpoints and
fixed completion probes run every 500 steps and at the requested stopping point.
Every 2,500 steps an additional hard link preserves the snapshot. Re-evaluate frozen
weights with `python progress_probes.py ~/modern/step-*.pt`. Probe accuracy requires
an exact greedy completion. These few prompts are diagnostics, not a general reasoning score.

For a controlled throughput comparison, run each configuration separately on the same
data and hardware. The timer covers data loading, gradient accumulation, clipping and
the optimizer update. It excludes validation, sampling and checkpoint I/O.

```bash
args=(--data "$DATA" --batch-size 8 --warmup 3 --steps 8)
python benchmark_pretrain.py "${args[@]}" --variant gpt
python benchmark_pretrain.py "${args[@]}" --variant modern
python benchmark_pretrain.py "${args[@]}" --variant modern --fused
python benchmark_pretrain.py "${args[@]}" --variant modern --fused --fused-output
python benchmark_pretrain.py "${args[@]}" --variant loop --fused --fused-output
python -m pytest -q test_fineweb.py test_modern.py test_progress_probes.py
```

### Sequence distillation from the frozen modern checkpoint

This pilot trains the student on answers written by two teachers and a small
set of questions with exact programmatic answers. It uses the student's GPT-2
tokenizer throughout. No token mapping between vocabularies is needed.

| Source | Train | Validation | How answers are obtained |
| --- | ---: | ---: | --- |
| Open | 7,000 | 350 | First short user/assistant pairs from [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), training shard 0, Smol-Magpie-Ultra short subset |
| Program | 2,000 | 100 | Counting, skip counting, arithmetic, sorting, comparisons and copying |
| Local teacher | 1,000 | 50 | Short explanations for word problems with an independently computed integer key |

The [SmolTalk dataset card](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
describes the Llama-3.1-405B-Instruct generation process and licensing of the
Smol-Magpie-Ultra subset. The downloader pins the source revision and checks the
shard digest. The length, language and topic filters are heuristic. Generated
answers can contain errors. The local teacher gets the question alone. Its final
integer must match the program's answer, but an explanation can still be wrong.

The proportions apply to **examples**. The manifest records actual input and
supervised token counts separately. Longer answers contribute more tokens to the
loss. Normalized questions are unique across both splits, and generated problem
keys are unique. They can share templates. Validation tests new examples of these
tasks and cannot establish broad reasoning ability.

Run the following from the chapter directory. Use a fresh directory outside the
repository. The example uses a locally obtained Qwen3.5-4B Q4_K_M GGUF and
llama.cpp with JSON Schema support. Adjust the number of slots for available RAM
and VRAM. Run teacher inference separately from student optimization.

```bash
B=~/distill-pilot
mkdir -p "$B"
python distill_open.py --cache "$B/cache" --output "$B/open.jsonl" --count 8000

# In a second terminal, set MODEL to the local teacher GGUF file.
llama-server --offline -m "$MODEL" --alias qwen35-4b-q4km --host 127.0.0.1 --port 18894 \
  -ngl all -np 8 -c 4096 -b 512 -ub 128 --reasoning off --no-webui --cache-ram 0 --no-cache-prompt

# Back in the first terminal. This command can continue a partially populated cache.
python distill_teacher.py --port 18894 --model qwen35-4b-q4km --jobs 8 --output "$B/teacher.jsonl"
# Stop the local server after generation.
python distill_mix.py --open-data "$B/open.jsonl" --teacher-data "$B/teacher.jsonl" --output "$B/data"

# Wait for successful completion of the base run and a frozen step 30000 checkpoint.
python distill_train.py --checkpoint ~/modern/step-30000.pt --expect-step 30000 \
  --data "$B/data" --run "$B/student" --epochs 1 --batch-size 4 --lr 1e-5 --fused
python -m pytest -q test_distill_*.py
```

The trainer starts a new optimizer, masks the prompt and padding, and includes
the answer and EOS in the loss. It accumulates eight microbatches per update
and weights them by supervised token count. Omit `--fused` to use the native path.
`metrics.jsonl` contains a baseline at epoch zero followed by one record per epoch.
Compare loss by source, exact program answers, fixed completion probes, and
`teacher_numbers` for up to 80 greedily generated tokens per word problem.
Check the format count alongside numerical accuracy. Exact string match is a
poor quality measure for open-ended text. The best fine-tuned epoch is written to
a separate `best.pt` even if it does not beat the baseline. Keep the base for
comparison and check `beats_baseline` before selecting a candidate.

## Single GPU speed comparisons

As mentioned above, I plan to elaborate more on the changes in the future. For now, this section contains a simple performance overview in terms of tokens/second for each modification. All experiments were run on A100 GPUs.

&nbsp;
### Baseline

Note that `00_orig.py` servers as the baseline and contains no significant modification and uses the code from Chapter 5 as is besides the following:

- 4 times larger context length (which explains the relatively large memory footprint of `00_orig.py` compared to Chapter 5);
- 4-times batch size changes (another contributor to the relatively large memory footprint of `00_orig.py`);
- a larger public domain book to increase the training data size. 

The hyperparameters are not very optimized for minimizing loss and reducing overfitting, and the text generated by the LLM at the very end may not be super sophisticated; however, this shouldn't matter as the main takeaway is the `tok/sec` metric that serves as a speed reference here (higher is better).

```bash
ubuntu@159-13-52-60:~$ python 00_orig.py
PyTorch version: 2.6.0+cu124
Using cuda
CUDA version: 12.4

Ep 1, Step 000000, Train: 9.535, Val: 9.609, Step tok/sec: 7238, Avg tok/sec: 0
Ep 1, Step 000015, Train: 6.201, Val: 6.152, Step tok/sec: 12545, Avg tok/sec: 12545
Ep 1, Step 000030, Train: 5.663, Val: 5.688, Step tok/sec: 12490, Avg tok/sec: 12517
Ep 1, Step 000045, Train: 5.316, Val: 5.362, Step tok/sec: 12541, Avg tok/sec: 12525
Every effort moves you, and's, and I am not be a

...

Ep 15, Step 000735, Train: 0.227, Val: 6.818, Step tok/sec: 11599, Avg tok/sec: 12248
Ep 15, Step 000750, Train: 0.300, Val: 6.895, Step tok/sec: 12530, Avg tok/sec: 12253
Ep 15, Step 000765, Train: 0.150, Val: 6.914, Step tok/sec: 12532, Avg tok/sec: 12259
Every effort moves you like best to think which he held in the room in him, the interest was the night, the realities of the affairs Bulstrode's duty, now!' the fact is another man, conquests

Allocated memory: 2.5069 GB
Reserved memory: 26.2617 GB
```

Note that `01_opt_single_gpu.py` contains all the modifications listed sequentially below. 

The comparison is always based on the average tok/sec and allocated memory after the first epoch from the previous section.

&nbsp;
### 1. Create causal mask on the fly

- Instead of saving the causal mask, this creates the causal mask on the fly to reduce memory usage (here it has minimal effect, but it can add up in long-context size models like Llama 3.2 with 131k-input-tokens support)

Before:
- `Avg tok/sec: 12525`
- `Reserved memory: 26.2617 GB`

After:
- `Avg tok/sec: 12526`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 2. Use  tensor cores

- Uses tensor cores (only works for Ampere GPUs like A100 and newer)

Before:
- `Avg tok/sec: 12526`
- `Reserved memory: 26.2422 GB`

After:
- `Avg tok/sec: 27648`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 3. Fused AdamW optimizer

- Uses the fused kernels for `AdamW` by setting `fused=True`

Before:
- `Avg tok/sec: 27648`
- `Reserved memory: 26.2422 GB`

After:
- `Avg tok/sec: 28399`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 4. Pinned memory in the data loader

- Uses `pin_memory=True` in the data loaders to pre-allocate and re-use GPU memory

Before:
- `Avg tok/sec: 28399`
- `Reserved memory: 26.2422 GB`

After:
- `Avg tok/sec: 28402`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 5. Using bfloat16 precision

- Switches from 32-bit float to 16-bit brain float (bfloat16) precision (for more on this topic, see my [article here](https://magazine.sebastianraschka.com/p/the-missing-bits-llama-2-weights))

Before:
- `Avg tok/sec: 28402`
- `Reserved memory: 26.2422 GB`

After:
- `Avg tok/sec: 45486`
- `Reserved memory: 13.7871 GB`

&nbsp;
### 6. Replacing from-scratch code by PyTorch classes

- Replaces the LayerNorm and GeLU from-scratch implementation by PyTorch's native implementations

Before:
- `Avg tok/sec: 45486`
- `Reserved memory: 13.7871 GB`

After:
- `Avg tok/sec: 55256`
- `Reserved memory: 11.5645 GB`

&nbsp;
### 7. Using FlashAttention

- Uses PyTorch's self-attention function with FlashAttention instead of our from-scratch multi-head attention implementation.


Before:
- `Avg tok/sec: 55256`
- `Reserved memory: 11.5645 GB`

After:
- `Avg tok/sec: 91901`
- `Reserved memory: 5.9004 GB`

&nbsp;
### 8. Using `pytorch.compile`

- Uses `torch.compile(model)`. Note that the first iterations are always slow before it picks up speed. Since the `Avg tok/sec` measurement only includes the first row from the average calculation, we now use the `Step tok/sec` at the end of epoch 1.


Before:
- `Avg tok/sec: 91901`
- `Reserved memory: 5.9004 GB`

After:
- `Step tok/sec: 112046`
- `Reserved memory: 6.1875 GB`

&nbsp;
### 9. Vocabulary padding

- Here, we slightly increase the vocabulary size from 50,257 to 50,304, which is the nearest multiple of 64. This tip was suggested to me by my former colleague Carlos Mocholi, who mentioned that it originally came from Andrej Karpathy (likely from [this post](https://x.com/karpathy/status/1621578354024677377)). Karpathy's recommendation is based on an interaction with the PyTorch team, who gave advice on `torch.compile` as mentioned by [Bertrand Maher](https://www.linkedin.com/feed/update/urn:li:activity:7309569006057795584?commentUrn=urn%3Ali%3Acomment%3A%28activity%3A7309569006057795584%2C7309754284185669632%29&dashCommentUrn=urn%3Ali%3Afsd_comment%3A%287309754284185669632%2Curn%3Ali%3Aactivity%3A7309569006057795584%29). A good resource for this are [NVIDIA's guidelines on tensor shapes](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html#tensor-core-shape), where batch sizes and linear layer dimensions are commonly chosen as multiples of certain values. Furthermore, the vocab-padding trick was described by NVIDIA's Megatron team a long time ago (see the 2019 [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) paper).

Before:
- `Step tok/sec: 112046`
- `Reserved memory: 6.1875 GB`

After:
- `Step tok/sec: 127345`
- `Reserved memory: 5.8906 GB`

&nbsp;
### 10. Increasing the batch size

- Lastly, we increase the batch size to the largest power of 2 supported by the GPU

Before:
- `Step tok/sec: 127345`
- `Reserved memory: 5.8906 GB`

After:
- `Step tok/sec: 142156`
- `Reserved memory: 22.5078 GB`


&nbsp;
## Multi-GPU speed comparisons

This may not be an entirely fair comparison as we now use 4 GPUs instead of 1, but using distributed data parallelism, the fastest multi-GPU technique that can be used if the training is not bottle-necked by limited GPU memory, can, of course, result in noticeable speed-ups:

Before (single GPU):
- `Step tok/sec: 142156`
- `Reserved memory: 22.5078 GB`

After (4 GPUs):
- `Step tok/sec: 419259`
- `Reserved memory: 22.7969 GB`
