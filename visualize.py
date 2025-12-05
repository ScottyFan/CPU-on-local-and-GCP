import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

if len(sys.argv) < 2:
    print("Usage: python visualize.py benchmark_results_XXXXXX.csv")
    sys.exit(1)

csv_file = sys.argv[1]

if not os.path.exists(csv_file):
    print(f"Error: {csv_file} not found")
    sys.exit(1)

df = pd.read_csv(csv_file)

base_name = csv_file.replace('.csv', '')

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('RAG System Performance Benchmark', fontsize=16, fontweight='bold')

ax1 = axes[0, 0]
ax1.bar(range(len(df)), df['total_time'], color='steelblue')
ax1.set_xlabel('Query Index')
ax1.set_ylabel('Time (seconds)')
ax1.set_title('Total Response Time per Query')
ax1.axhline(y=df['total_time'].mean(), color='r', linestyle='--', label=f'Avg: {df["total_time"].mean():.2f}s')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2 = axes[0, 1]
ax2.bar(range(len(df)), df['tokens_per_second'], color='green')
ax2.set_xlabel('Query Index')
ax2.set_ylabel('Tokens/Second')
ax2.set_title('Generation Speed (Tokens per Second)')
ax2.axhline(y=df['tokens_per_second'].mean(), color='r', linestyle='--', label=f'Avg: {df["tokens_per_second"].mean():.1f} TPS')
ax2.legend()
ax2.grid(True, alpha=0.3)

ax3 = axes[1, 0]
times_data = [df['embed_time'], df['gen_time']]
ax3.boxplot(times_data, labels=['Embedding', 'Generation'])
ax3.set_ylabel('Time (seconds)')
ax3.set_title('Time Distribution by Component')
ax3.grid(True, alpha=0.3)

ax4 = axes[1, 1]
ax4.bar(range(len(df)), df['gpu_memory_gb'], color='orange')
ax4.set_xlabel('Query Index')
ax4.set_ylabel('GPU Memory (GB)')
ax4.set_title('GPU Memory Usage per Query')
ax4.axhline(y=df['gpu_memory_gb'].mean(), color='r', linestyle='--', label=f'Avg: {df["gpu_memory_gb"].mean():.2f}GB')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()

output_file = f'{base_name}_charts.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Charts saved to: {output_file}")

print("\nSummary Statistics:")
print(f"Average Total Time: {df['total_time'].mean():.2f}s (±{df['total_time'].std():.2f})")
print(f"Average Tokens/Second: {df['tokens_per_second'].mean():.1f} (±{df['tokens_per_second'].std():.1f})")
print(f"Average GPU Memory: {df['gpu_memory_gb'].mean():.2f}GB (±{df['gpu_memory_gb'].std():.2f})")
print(f"Min Response Time: {df['total_time'].min():.2f}s")
print(f"Max Response Time: {df['total_time'].max():.2f}s")
