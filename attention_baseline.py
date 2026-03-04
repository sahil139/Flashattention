import torch
import torch.nn.functional as F
import math
import time
from typing import Tuple, Optional
import gc

def naive_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, scale: Optional[float] = None ) -> torch.Tensor:
    batch, heads, seq_len, head_dim = Q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    
    attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
    attn_probs = F.softmax(attn_scores, dim=-1)
    output = torch.matmul(attn_probs, V)
    return output


def tiled_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, block_size: int = 64, scale: Optional[float] = None) -> torch.Tensor:

    batch, heads, seq_len, head_dim = Q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    output = torch.zeros_like(Q)
    
    row_max = torch.full((batch, heads, seq_len, 1), float('-inf'), device=Q.device, dtype=Q.dtype)
    row_sum = torch.zeros((batch, heads, seq_len, 1), device=Q.device, dtype=Q.dtype)
    
    num_blocks = (seq_len + block_size - 1) // block_size
    
    for j in range(num_blocks):
        kv_start = j * block_size
        kv_end = min((j + 1) * block_size, seq_len)
        
        K_block = K[:, :, kv_start:kv_end, :]  # (B, H, block, D)
        V_block = V[:, :, kv_start:kv_end, :]  # (B, H, block, D)
        scores_block = torch.matmul(Q, K_block.transpose(-2, -1)) * scale
        
        block_max = scores_block.max(dim=-1, keepdim=True).values
        new_max = torch.maximum(row_max, block_max)
        exp_diff_old = torch.exp(row_max - new_max)
        row_sum = row_sum * exp_diff_old
        output = output * exp_diff_old
        exp_scores = torch.exp(scores_block - new_max)
        row_sum = row_sum + exp_scores.sum(dim=-1, keepdim=True)
        
        output = output + torch.matmul(exp_scores, V_block)
        row_max = new_max
    
    output = output / row_sum
    return output


def measure_peak_memory(device: torch.device) -> float:
    if device.type == 'cuda':
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return 0.0

def reset_memory_stats(device: torch.device):
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    gc.collect()


def benchmark_attention(attention_fn, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, num_warmup: int = 3, num_runs: int = 10, **kwargs) -> Tuple[float, float, torch.Tensor]:
    device = Q.device
    
    for _ in range(num_warmup):
        _ = attention_fn(Q, K, V, **kwargs)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    reset_memory_stats(device)
    
    times = []
    for _ in range(num_runs):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        start = time.perf_counter()
        output = attention_fn(Q, K, V, **kwargs)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        end = time.perf_counter()
        times.append((end - start) * 1000) 
    avg_time = sum(times) / len(times)
    peak_memory = measure_peak_memory(device)
    return avg_time, peak_memory, output


def run_comparison(batch_size: int = 2, num_heads: int = 8, seq_len: int = 1024, head_dim: int = 64, block_size: int = 64, device: str = 'cuda', dtype: torch.dtype = torch.float32) -> dict:

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"Attention Benchmark")
    print(f"{'='*60}")
    print(f"Configuration:")
    print(f"  Batch size:    {batch_size}")
    print(f"  Num heads:     {num_heads}")
    print(f"  Sequence len:  {seq_len}")
    print(f"  Head dim:      {head_dim}")
    print(f"  Block size:    {block_size}")
    print(f"  Device:        {device}")
    print(f"  Dtype:         {dtype}")
    print(f"{'='*60}\n")
    
    torch.manual_seed(42)
    Q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    K = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    V = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    results = {}
    
    print("Running Naive Attention...")
    reset_memory_stats(device)
    naive_time, naive_memory, naive_output = benchmark_attention(naive_attention, Q, K, V)
    results['naive'] = {'time_ms': naive_time, 'memory_mb': naive_memory}
    print(f"  Time: {naive_time:.2f} ms")
    print(f"  Peak Memory: {naive_memory:.2f} MB\n")
    
    print("Running Tiled Attention...")
    reset_memory_stats(device)
    tiled_time, tiled_memory, tiled_output = benchmark_attention(tiled_attention, Q, K, V, block_size=block_size)
    results['tiled'] = {'time_ms': tiled_time, 'memory_mb': tiled_memory}
    print(f"  Time: {tiled_time:.2f} ms")
    print(f"  Peak Memory: {tiled_memory:.2f} MB\n")
    
    max_diff = (naive_output - tiled_output).abs().max().item()
    mean_diff = (naive_output - tiled_output).abs().mean().item()
    results['correctness'] = {'max_diff': max_diff, 'mean_diff': mean_diff}
    
    print(f"{'='*60}")
    print("Correctness Check:")
    print(f"  Max absolute difference: {max_diff:.2e}")
    print(f"  Mean absolute difference: {mean_diff:.2e}")
    print(f"  Match: {'YES' if max_diff < 1e-4 else 'CLOSE' if max_diff < 1e-2 else 'NO'}")
    print(f"{'='*60}\n")
    
    print(f"{'='*60}")
    print("Summary:")
    print(f"{'='*60}")
    print(f"{'Method':<15} {'Time (ms)':<15} {'Memory (MB)':<15}")
    print(f"{'-'*45}")
    print(f"{'Naive':<15} {naive_time:<15.2f} {naive_memory:<15.2f}")
    print(f"{'Tiled':<15} {tiled_time:<15.2f} {tiled_memory:<15.2f}")
    print(f"{'-'*45}")

    speedup = naive_time / tiled_time if tiled_time > 0 else float('inf')
    memory_ratio = naive_memory / tiled_memory if tiled_memory > 0 else float('inf')
    
    print(f"\nTiled vs Naive:")
    print(f"  Speedup: {speedup:.2f}x {'(faster)' if speedup > 1 else '(slower)'}")
    print(f"  Memory ratio: {memory_ratio:.2f}x {'(less memory)' if memory_ratio > 1 else '(more memory)'}")
    print(f"{'='*60}\n")
    
    results['speedup'] = speedup
    results['memory_ratio'] = memory_ratio
    return results


def run_scaling_study(seq_lengths: list = [256, 512, 1024, 2048, 4096], batch_size: int = 2, num_heads: int = 8, head_dim: int = 64, block_size: int = 64, device: str = 'cuda'):

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}")
    print("SCALING STUDY: Memory and Runtime vs Sequence Length")
    print(f"{'='*70}\n")
    results = []
    
    for seq_len in seq_lengths:
        print(f"\n--- Sequence Length: {seq_len} ---")
        
        try:
            torch.manual_seed(42)
            Q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
            K = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
            V = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
            reset_memory_stats(device)
            try:
                naive_time, naive_mem, _ = benchmark_attention(
                    naive_attention, Q, K, V, num_warmup=2, num_runs=5
                )
            except torch.cuda.OutOfMemoryError:
                naive_time, naive_mem = float('nan'), float('nan')
                print("  Naive: OOM")
            
            reset_memory_stats(device)
            tiled_time, tiled_mem, _ = benchmark_attention(
                tiled_attention, Q, K, V, block_size=block_size, num_warmup=2, num_runs=5
            )
            
            results.append({'seq_len': seq_len, 'naive_time': naive_time, 'naive_mem': naive_mem,'tiled_time': tiled_time, 'tiled_mem': tiled_mem})
            
            print(f"  Naive:  {naive_time:>8.2f} ms, {naive_mem:>8.2f} MB")
            print(f"  Tiled:  {tiled_time:>8.2f} ms, {tiled_mem:>8.2f} MB")
            
            del Q, K, V
            reset_memory_stats(device)
            
        except torch.cuda.OutOfMemoryError:
            print(f"  Skipping seq_len={seq_len} due to OOM")
            break
    
    print(f"\n{'='*70}")
    print("SCALING STUDY RESULTS")
    print(f"{'='*70}")
    print(f"{'Seq Len':<10} {'Naive (ms)':<12} {'Tiled (ms)':<12} {'Naive (MB)':<12} {'Tiled (MB)':<12}")
    print(f"{'-'*58}")
    
    for r in results:
        naive_t = f"{r['naive_time']:.2f}" if not math.isnan(r['naive_time']) else "OOM"
        naive_m = f"{r['naive_mem']:.2f}" if not math.isnan(r['naive_mem']) else "OOM"
        print(f"{r['seq_len']:<10} {naive_t:<12} {r['tiled_time']:<12.2f} {naive_m:<12} {r['tiled_mem']:<12.2f}")
    
    print(f"{'='*70}\n")
    
    return results


if __name__ == "__main__":
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("CUDA not available, running on CPU (memory tracking limited)")
    
    results = run_comparison(
        batch_size=2,
        num_heads=8,
        seq_len=1024,
        head_dim=64,
        block_size=64
    )
    
    print("\n" + "="*70)
    print("Starting scaling study...")
    print("="*70)
    
    scaling_results = run_scaling_study(
        seq_lengths=[256, 512, 1024, 2048],
        batch_size=2,
        num_heads=8,
        head_dim=64,
        block_size=64
    )
