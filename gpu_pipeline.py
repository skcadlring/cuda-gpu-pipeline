import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
import numpy as np
import matplotlib.pyplot as plt
import time

device = cuda.Device(0)
print(f"GPU:                {device.name()}")
print(f"VRAM:               {device.total_memory() / 1e9:.2f} GB")
print(f"Streaming Multis:   {device.get_attribute(cuda.device_attribute.MULTIPROCESSOR_COUNT)}")
print(f"Max Shared Mem:     {device.get_attribute(cuda.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK) / 1024:.0f} KB / block")
print(f"Max Threads/Block:  {device.get_attribute(cuda.device_attribute.MAX_THREADS_PER_BLOCK)}")

mod = SourceModule("""
// ── Kernel 1: Normalize ──────────────────────────────────────
// Converts uint8 [0,255] → float32 [0.0,1.0]
// Simulates post-nvJPEG GPU decode output stage
__global__ void normalize(unsigned char* input, float* output,
                           int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = input[idx] / 255.0f;
    }
}

// ── Kernel 2: Gaussian Blur (Shared Memory Tiled) ────────────
// Variable kernel size; halo loaded into shared memory to
// reduce global memory bandwidth pressure
__global__ void gaussian_blur(float* input, float* output,
                               float* kernel, int width, int height,
                               int ksize) {
    extern __shared__ float smem[];
    int half = ksize / 2;
    int tx = threadIdx.x, ty = threadIdx.y;
    int x  = blockIdx.x * blockDim.x + tx;
    int y  = blockIdx.y * blockDim.y + ty;

    int smem_w = blockDim.x + 2 * half;
    int smem_h = blockDim.y + 2 * half;

    for (int dy = ty; dy < smem_h; dy += blockDim.y) {
        for (int dx = tx; dx < smem_w; dx += blockDim.x) {
            int gx = blockIdx.x * blockDim.x - half + dx;
            int gy = blockIdx.y * blockDim.y - half + dy;
            gx = max(0, min(gx, width  - 1));
            gy = max(0, min(gy, height - 1));
            smem[dy * smem_w + dx] = input[gy * width + gx];
        }
    }
    __syncthreads();

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int ky = 0; ky < ksize; ky++)
            for (int kx = 0; kx < ksize; kx++)
                sum += smem[(ty+ky)*smem_w + (tx+kx)] * kernel[ky*ksize+kx];
        output[y * width + x] = sum;
    }
}

// ── Kernel 3: Sobel Edge Detection ──────────────────────────
// 3×3 Sobel operator: gradient magnitude sqrt(Gx²+Gy²)
__global__ void sobel_edge(float* input, float* output,
                            int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x > 0 && x < width-1 && y > 0 && y < height-1) {
        float Gx = -input[(y-1)*width+(x-1)] + input[(y-1)*width+(x+1)]
                   -2*input[y*width+(x-1)]   + 2*input[y*width+(x+1)]
                   -input[(y+1)*width+(x-1)] + input[(y+1)*width+(x+1)];
        float Gy = -input[(y-1)*width+(x-1)] - 2*input[(y-1)*width+x] - input[(y-1)*width+(x+1)]
                   +input[(y+1)*width+(x-1)] + 2*input[(y+1)*width+x] + input[(y+1)*width+(x+1)];
        output[y*width+x] = sqrtf(Gx*Gx + Gy*Gy);
    }
}

// ── Helper: Partial bubble sort for median kernel ───────────
__device__ void bubble_partial(float* arr, int n, int target_pos) {
    for (int i = 0; i <= target_pos; i++)
        for (int j = 0; j < n-i-1; j++)
            if (arr[j] > arr[j+1]) {
                float tmp = arr[j]; arr[j] = arr[j+1]; arr[j+1] = tmp;
            }
}

// ── Kernel 4: Median Filter (Variable Kernel Size) ──────────
// Demonstrates super-linear time growth as ksize increases:
// O(ksize^2 * log(ksize^2)) due to partial sort per pixel
// Max supported: 15×15 (225 elements in register window)
__global__ void median_filter(float* input, float* output,
                               int width, int height, int ksize) {
    int x    = blockIdx.x * blockDim.x + threadIdx.x;
    int y    = blockIdx.y * blockDim.y + threadIdx.y;
    int half = ksize / 2;
    if (x < width && y < height) {
        float window[225];
        int count = 0;
        for (int ky = -half; ky <= half; ky++)
            for (int kx = -half; kx <= half; kx++) {
                int nx = max(0, min(x+kx, width-1));
                int ny = max(0, min(y+ky, height-1));
                window[count++] = input[ny*width+nx];
            }
        int median_pos = count / 2;
        bubble_partial(window, count, median_pos);
        output[y*width+x] = window[median_pos];
    }
}

    sigma = ksize / 6.0
    ax    = np.arange(-(ksize//2), ksize//2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2)).astype(np.float32)
    return k / k.sum()

def cuda_timed(func, *args, **kwargs):

    start = cuda.Event()
    end   = cuda.Event()
    start.record()
    func(*args, **kwargs)
    end.record()
    end.synchronize()
    return start.time_till(end)

print("✓ Helper functions ready.")

W, H = 1920, 1080
N    = W * H
RUNS = 5

img_host  = np.random.randint(0, 255, (H, W), dtype=np.uint8)
img_gpu   = cuda.mem_alloc(N)
float_in  = cuda.mem_alloc(N * 4)
float_out = cuda.mem_alloc(N * 4)
float_tmp = cuda.mem_alloc(N * 4)
cuda.memcpy_htod(img_gpu, img_host)

block = (16, 16, 1)
grid  = ((W + 15)//16, (H + 15)//16, 1)

normalize_kernel(img_gpu, float_in, np.int32(W), np.int32(H),
                 block=block, grid=grid)

kernel_sizes = [3, 5, 7, 9, 11, 13, 15]
gauss_times  = []
median_times = []
smem_usage   = []

print(f"Resolution: {W}×{H} | Runs per config: {RUNS}")
print(f"{'KSize':>7} | {'Gaussian(ms)':>12} | {'Median(ms)':>10} | {'SMEM(KB)':>8}")
print("─" * 52)

for ksize in kernel_sizes:
    g_kernel     = make_gaussian_kernel(ksize)
    g_kernel_gpu = cuda.mem_alloc(g_kernel.nbytes)
    cuda.memcpy_htod(g_kernel_gpu, g_kernel)

    half     = ksize // 2
    smem_w   = 16 + 2 * half
    smem_h   = 16 + 2 * half
    smem_b   = smem_w * smem_h * 4
    smem_usage.append(smem_b / 1024)

    gt = np.mean([
        cuda_timed(gaussian_kernel, float_in, float_out, g_kernel_gpu,
                   np.int32(W), np.int32(H), np.int32(ksize),
                   block=block, grid=grid, shared=smem_b)
        for _ in range(RUNS)
    ])
    gauss_times.append(gt)

    mt = np.mean([
        cuda_timed(median_kernel_fn, float_in, float_tmp,
                   np.int32(W), np.int32(H), np.int32(ksize),
                   block=block, grid=grid)
        for _ in range(RUNS)
    ])
    median_times.append(mt)

    print(f"{ksize:>4}×{ksize:<4}| {gt:>12.3f} | {mt:>10.2f} | {smem_b/1024:>8.2f}")

print("\n✓ Kernel size sweep complete.")

W2, H2    = 1280, 720
N2        = W2 * H2
N_IMAGES  = 120

print(f"\n=== Multi-Stream Pipeline Benchmark ===")
print(f"Resolution: {W2}×{H2} | Images: {N_IMAGES}")
print(f"{'Streams':>8} | {'Time(s)':>8} | {'FPS':>8} | {'Speedup':>8}")
print("─" * 42)

block2 = (16, 16, 1)
grid2  = ((W2+15)//16, (H2+15)//16, 1)
g_k5   = make_gaussian_kernel(5)

stream_configs = [1, 2, 4, 8]
fps_results    = {}
time_results   = {}

for n_streams in stream_configs:
    streams    = [cuda.Stream() for _ in range(n_streams)]
    bufs_in    = [cuda.mem_alloc(N2)     for _ in range(n_streams)]
    bufs_float = [cuda.mem_alloc(N2 * 4) for _ in range(n_streams)]
    bufs_blur  = [cuda.mem_alloc(N2 * 4) for _ in range(n_streams)]
    bufs_edge  = [cuda.mem_alloc(N2 * 4) for _ in range(n_streams)]
    gk_gpu     = cuda.mem_alloc(g_k5.nbytes)
    cuda.memcpy_htod(gk_gpu, g_k5)

    half2  = 2
    smem_b2 = (16 + 2*half2)**2 * 4
    imgs = [np.random.randint(0, 255, (H2, W2), dtype=np.uint8) for _ in range(N_IMAGES)]

    cuda.Context.synchronize()
    t0 = time.perf_counter()

    for i in range(N_IMAGES):
        si = i % n_streams
        st = streams[si]
        cuda.memcpy_htod_async(bufs_in[si], imgs[i], st)
        normalize_kernel(bufs_in[si], bufs_float[si],
                         np.int32(W2), np.int32(H2),
                         block=block2, grid=grid2, stream=st)
        gaussian_kernel(bufs_float[si], bufs_blur[si], gk_gpu,
                        np.int32(W2), np.int32(H2), np.int32(5),
                        block=block2, grid=grid2,
                        shared=smem_b2, stream=st)
        sobel_kernel(bufs_blur[si], bufs_edge[si],
                     np.int32(W2), np.int32(H2),
                     block=block2, grid=grid2, stream=st)

    for s in streams:
        s.synchronize()

    elapsed = time.perf_counter() - t0
    fps     = N_IMAGES / elapsed
    fps_results[n_streams]  = fps
    time_results[n_streams] = elapsed

    speedup = time_results[1] / elapsed
    print(f"{n_streams:>8} | {elapsed:>8.3f} | {fps:>8.1f} | {speedup:>8.2f}x")

print("\n✓ Multi-stream benchmark complete.")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.patch.set_facecolor('#0f172a')

def style_ax(ax, spine_color):
    ax.set_facecolor('#1e293b')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(spine_color)
    ax.spines['left'].set_color(spine_color)

ax = axes[0, 0]; style_ax(ax, '#4fc3f7')
ax.plot(kernel_sizes, gauss_times, 'o-', color='#4fc3f7', lw=2, ms=8)
ax.fill_between(kernel_sizes, gauss_times, alpha=0.2, color='#4fc3f7')
for k, t in zip(kernel_sizes, gauss_times):
    ax.annotate(f'{t:.2f}ms', (k, t), textcoords="offset points",
                xytext=(0, 8), ha='center', fontsize=8, color='white')
ax.set_title('Gaussian Blur: Time vs Kernel Size', fontweight='bold')
ax.set_xlabel('Kernel Size'); ax.set_ylabel('Time (ms)')

ax = axes[0, 1]; style_ax(ax, '#f06292')
ax.plot(kernel_sizes, median_times, 's-', color='#f06292', lw=2, ms=8)
ax.fill_between(kernel_sizes, median_times, alpha=0.2, color='#f06292')
for k, t in zip(kernel_sizes, median_times):
    ax.annotate(f'{t:.0f}ms', (k, t), textcoords="offset points",
                xytext=(0, 8), ha='center', fontsize=8, color='white')
ax.set_title('Median Filter: Super-linear Growth', fontweight='bold')
ax.set_xlabel('Kernel Size'); ax.set_ylabel('Time (ms)')

ax = axes[0, 2]; style_ax(ax, '#81c784')
bar_colors = ['#81c784' if s < 32 else '#ffb74d' if s < 48 else '#f06292'
              for s in smem_usage]
bars = ax.bar(kernel_sizes, smem_usage, color=bar_colors, width=1.5, edgecolor='none')
ax.axhline(y=48, color='#ff5252', ls='--', alpha=0.7, label='48 KB limit')
for bar, val in zip(bars, smem_usage):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
            f'{val:.1f}KB', ha='center', va='bottom', fontsize=8, color='white')
ax.set_title('Shared Memory per Block', fontweight='bold')
ax.set_xlabel('Kernel Size'); ax.set_ylabel('SMEM (KB)')
ax.legend(facecolor='#1e293b', labelcolor='white')

ax = axes[1, 0]; style_ax(ax, '#4fc3f7')
labels = [f'{n} Stream{"s" if n>1 else ""}' for n in stream_configs]
fps_v  = [fps_results[n] for n in stream_configs]
b = ax.bar(labels, fps_v, color=['#4fc3f7','#81c784','#ffb74d','#ba68c8'], edgecolor='none')
for bar, val in zip(b, fps_v):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f'{val:.0f} FPS', ha='center', va='bottom',
            fontsize=9, color='white', fontweight='bold')
ax.set_title('FPS by Stream Config\n(1280×720, 120 imgs)', fontweight='bold')
ax.set_ylabel('Frames Per Second')

ax = axes[1, 1]; style_ax(ax, '#ffb74d')
speedups = [time_results[1] / time_results[n] for n in stream_configs]
ax.plot(stream_configs, speedups, 'D-', color='#ffb74d', lw=2, ms=10)
ax.axhline(y=1.0, color='white', ls='--', alpha=0.3)
for n, s in zip(stream_configs, speedups):
    ax.annotate(f'{s:.2f}×', (n, s), textcoords="offset points",
                xytext=(5, 5), fontsize=9, color='white', fontweight='bold')
ax.set_title('Speedup vs Single Stream', fontweight='bold')
ax.set_xlabel('Number of Streams'); ax.set_ylabel('Speedup')
ax.set_xticks(stream_configs)

ax = axes[1, 2]; ax.set_facecolor('#1e293b'); ax.axis('off')
rows = [[f'{n} Stream{"s" if n>1 else ""}',
         f'{time_results[n]:.3f}s',
         f'{fps_results[n]:.0f}',
         f'{time_results[1]/time_results[n]:.2f}×']
        for n in stream_configs]
tbl = ax.table(cellText=rows,
               colLabels=['Config', 'Time', 'FPS', 'Speedup'],
               cellLoc='center', loc='center',
               cellColours=[['#2d3748']*4]*4,
               colColours=['#4fc3f7']*4)
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1.2, 1.8)
for (r, c), cell in tbl.get_celld().items():
    cell.set_text_props(color='white'); cell.set_edgecolor('#4fc3f7')
ax.set_title('Pipeline Results Summary', color='white', fontweight='bold', pad=80)

plt.suptitle('GPU Image Processing Pipeline — CUDA Results\n'
             'Idea 3: Multi-Stream Overlap  |  Idea 4: Kernel Size Sweep',
             color='white', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('results.png', dpi=150, bbox_inches='tight', facecolor='#0f172a')
plt.show()
print("✓ Saved results.png — right-click to download for your paper/PPT.")
