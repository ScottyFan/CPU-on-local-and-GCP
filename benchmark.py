import os
import json
import time
import torch
import csv
from datetime import datetime
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
warnings.filterwarnings('ignore')

device = "cuda" if torch.cuda.is_available() else "cpu"

save_spot = "universal_game_index"
model_name = "Qwen/Qwen3-4B"

test_queries = [
    "Who is Geralt?",
    "What is a witcher?",
    "Tell me about the Wild Hunt",
    "What monsters can I find in The Witcher?",
    "How do I fight drowners?",
    "Compare the elves in The Witcher and Dragon Age",
    "Tell me the story of Lara Dorren",
    "What happened at Kaer Morhen?",
    "Who is Jacques de Aldersberg?",
    "Tell me about Geralt's silver sword"
]

print("="*60)
print("RAG System Benchmark")
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
print("="*60)

print("\nLoading models...")
start_load = time.time()

embedder = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': device}
)

memory = FAISS.load_local(save_spot, embedder, allow_dangerous_deserialization=True)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
brain = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

load_time = time.time() - start_load
print(f"Models loaded in {load_time:.2f}s")

results = []

print("\nRunning benchmark...")
for idx, query in enumerate(test_queries):
    print(f"[{idx+1}/{len(test_queries)}] Testing: {query[:50]}...")
    
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    
    start_total = time.time()
    
    start_embed = time.time()
    relevant_stuff = memory.similarity_search(query, k=3)
    embed_time = time.time() - start_embed
    
    context_str = "\n\n".join([f"[{d.metadata['game']}] {d.page_content}" for d in relevant_stuff])
    
    messages = [
        {"role": "system", "content": "You are a knowledgeable game librarian NPC."},
        {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {query}"}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(device)
    input_tokens = len(model_inputs.input_ids[0])
    
    start_gen = time.time()
    generated_ids = brain.generate(
        **model_inputs,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.8,
        do_sample=True
    )
    gen_time = time.time() - start_gen
    
    output_tokens = len(generated_ids[0]) - input_tokens
    
    total_time = time.time() - start_total
    
    if device == "cuda":
        torch.cuda.synchronize()
        gpu_memory = torch.cuda.max_memory_allocated() / 1024**3
    else:
        gpu_memory = 0
    
    tps = output_tokens / gen_time if gen_time > 0 else 0
    
    result = {
        "query": query,
        "total_time": total_time,
        "embed_time": embed_time,
        "gen_time": gen_time,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens_per_second": tps,
        "gpu_memory_gb": gpu_memory
    }
    
    results.append(result)
    print(f"   Total: {total_time:.2f}s | Gen: {gen_time:.2f}s | TPS: {tps:.1f}")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_file = f"benchmark_results_{timestamp}.csv"

with open(csv_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to: {csv_file}")

avg_total = sum(r['total_time'] for r in results) / len(results)
avg_gen = sum(r['gen_time'] for r in results) / len(results)
avg_tps = sum(r['tokens_per_second'] for r in results) / len(results)
avg_gpu = sum(r['gpu_memory_gb'] for r in results) / len(results)

print("\n" + "="*60)
print("BENCHMARK SUMMARY")
print("="*60)
print(f"Total Queries: {len(results)}")
print(f"Average Total Time: {avg_total:.2f}s")
print(f"Average Generation Time: {avg_gen:.2f}s")
print(f"Average Tokens/Second: {avg_tps:.1f}")
print(f"Average GPU Memory: {avg_gpu:.2f} GB")
print(f"Model Load Time: {load_time:.2f}s")
print("="*60)

report_file = f"benchmark_report_{timestamp}.txt"
with open(report_file, 'w', encoding='utf-8') as f:
    f.write("="*60 + "\n")
    f.write("RAG System Performance Report\n")
    f.write("="*60 + "\n\n")
    f.write(f"Timestamp: {timestamp}\n")
    f.write(f"Device: {device}\n")
    if device == "cuda":
        f.write(f"GPU: {torch.cuda.get_device_name(0)}\n")
        f.write(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB\n")
    f.write(f"Model: {model_name}\n\n")
    
    f.write("PERFORMANCE METRICS\n")
    f.write("-"*60 + "\n")
    f.write(f"Total Queries Tested: {len(results)}\n")
    f.write(f"Model Load Time: {load_time:.2f}s\n")
    f.write(f"Average Total Time per Query: {avg_total:.2f}s\n")
    f.write(f"Average Embedding Time: {sum(r['embed_time'] for r in results) / len(results):.3f}s\n")
    f.write(f"Average Generation Time: {avg_gen:.2f}s\n")
    f.write(f"Average Tokens per Second: {avg_tps:.1f}\n")
    f.write(f"Average GPU Memory Usage: {avg_gpu:.2f} GB\n\n")
    
    f.write("DETAILED RESULTS\n")
    f.write("-"*60 + "\n")
    for i, r in enumerate(results, 1):
        f.write(f"{i}. {r['query']}\n")
        f.write(f"   Total: {r['total_time']:.2f}s | Gen: {r['gen_time']:.2f}s | TPS: {r['tokens_per_second']:.1f}\n")
        f.write(f"   Tokens: {r['output_tokens']} | GPU: {r['gpu_memory_gb']:.2f}GB\n\n")

print(f"Report saved to: {report_file}")
