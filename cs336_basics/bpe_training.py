import json

import psutil
from cs336_basics import bpe
import os
from multiprocessing import Pool
from pathlib import Path
from collections import Counter
import time

file_path = Path(__file__).parent.parent / "data" / "TinyStoriesV2-GPT4-train.txt"
special_token = ['<|endoftext|>']

def work(chunk):
    return bpe.cal_word_freq(chunk, pattern=bpe.PAT, special_tokens=special_token)

dir_path = "./tokenizer_model"
vocab_path = "./tokenizer_model/tiny-vocab.json"
merges_path = "./tokenizer_model/tiny-merges.json"

def save_tokenizer(vocabs, merges, output_dir=dir_path):
    os.makedirs(output_dir, exist_ok=True)
    
    # 构建 vocab 映射 (token -> index)
    # 假设 vocabs 是一个包含所有 token 的 list
    # vocab_dict = {token: i for i, token in enumerate(vocabs)}
    with open(vocab_path, "w", encoding="utf-8") as f:
        vocab_to_save = {word_id: word_bytes.decode('latin-1') for word_id, word_bytes in vocabs.items()}
        json.dump(vocab_to_save, f)
        
    # 保存 merges
    with open(merges_path, "w", encoding="utf-8") as f:
        json.dump([ [merge[0].decode('latin-1'), merge[1].decode('latin-1')] for merge in merges], f)

def load_tokenizer():
    vocabs = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        vocabs = {int(word_id): word_bytes.encode('latin-1') for word_id, word_bytes in data.items()}
    
    merges = []
    with open(merges_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        merges = [(item[0].encode('latin-1'), item[1].encode('latin-1')) for item in data]
    
    return vocabs, merges

def get_total_memory():
    # 获取当前主进程
    parent = psutil.Process(os.getpid())
    # 获取所有子进程
    children = parent.children(recursive=True)
    
    total_mem = parent.memory_info().rss
    for child in children:
        try:
            total_mem += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
            
    return total_mem / 1024 / 1024  # 转换为 MB

if __name__ == "__main__":
    num_processes = 8
    vocab_size = 10000
    t0 = time.time()
    print("Training BPE tokenizer...")
    with open(file_path, "rb") as f:
        boundaries = bpe.find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        chunks = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            chunks.append(chunk)
        
    t1 = time.time()
    print(f"Chunking done in {t1 - t0:.2f} seconds.")

    vocabs = bpe.init_vocab(special_token)
    with Pool(processes=num_processes) as pool:
        results = pool.map(work, chunks)
    print("Memory used (MB):", get_total_memory())
    
    t2 = time.time()
    print(f"Token frequency calculation done in {t2 - t1:.2f} seconds.")

    total_counter = Counter()
    for counter in results:
        total_counter.update(counter)
    word_freq = dict(total_counter)
    num_merges = vocab_size - len(vocabs)
    vocabs, merges = bpe.merges(num_merges, word_freq, vocabs)
    save_tokenizer(vocabs, merges, output_dir=dir_path)
    t3 = time.time()
    print(f"BPE training done in {t3 - t2:.2f} seconds.")
    print(f"Total time: {t3 - t0:.2f} seconds.")