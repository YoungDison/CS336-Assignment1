import regex as re
import heapq
import os
from typing import BinaryIO

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

class DecidingPair:
    def __init__(self, pair:tuple[bytes,bytes]):
        # self.dict = {v:k for k,v in origin_vocab.items()}
        self.pair = pair  # pair 是 tuple[bytes, bytes]

    def __lt__(self, other):
        # 核心：反转比较逻辑。
        # 当 heapq 比较两个 DecidingPair 时，我们告诉它：
        # 如果 self.pair 字典序更大，则认为 self < other。
        
        return self.pair > other.pair

def cal_word_freq(string:str, pattern:str = PAT, special_tokens:list[str] = []) -> dict[str,int]:
    """
    Calculate the frequency of each word in the input string using a regex pattern.

    Args:
        string (str): The input string to analyze.
        pattern (str): The regex pattern to use for tokenization. Default is PAT.
    Returns:
        dict[str, int]: A dictionary mapping words to their frequencies.
    """
    if special_tokens:
        special_tokens_pattern = "|".join(map(re.escape, special_tokens))
        split_parts = re.split(special_tokens_pattern, string)
    else: 
        split_parts = [string]
    words_freq :dict[str, int] = {}
    for part in split_parts:
        words_iter = re.finditer(pattern, part)
        for match in words_iter:
            word = match.group()
            words_freq[word] = words_freq.get(word, 0) + 1
    return words_freq

def init_vocab(special_tokens:list[str]) -> dict[int, bytes]:
    """
    Initialize the vocabulary with byte values and special tokens. Inorder to pass the test, we need to
    change the order of original byte values and put the special tokens at the beginning of the vocab.
    see commom.py and train-bpe-reference-vocab.json for reasons.

    Args:
        special_tokens (list[bytes]): A list of special tokens to include in the vocabulary.

    Returns:
        dict[int, bytes]: A dictionary mapping byte values and special tokens to their corresponding byte sequences.
    """
    vocab = {i: tokens.encode("utf-8") for i, tokens in enumerate(special_tokens)}
    start_idx = len(special_tokens)
    # below is from function gpt2_bytes_to_unicode in common.py
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
    for b in bs:
        vocab[start_idx] = bytes([b])
        start_idx += 1
    return vocab

def merges(num_merges: int, words_set:dict[str, int], origin_vocab: dict[int, bytes]) \
    -> tuple[list[tuple[bytes, bytes]], dict[int, bytes]]:
    """
    Perform byte pair encoding merges on the given words.

    Args:
        num_merges (int): Number of merges to perform.
        words_set (dict[str, int]): A dictionary mapping words (as strings) to their frequencies.
        start_idx (int): The starting index for new byte values.

    Returns:
        tuple: A tuple containing:
            - A list of tuples representing the merged byte pairs.
            - A dictionary mapping new byte values to their corresponding byte sequences.
    """
    # Initialize data structures
    words_list :list[dict] = [] #dict with "tokens" and "count" 
    freq_dict :dict[tuple[bytes, bytes], int] = {}
    locat_dict :dict[tuple[bytes, bytes], set[tuple[int, int]]] = {}
    for i, (key, value) in enumerate(words_set.items()):
        bytes_list = [bytes([b]) for b in key.encode('utf-8')]
        tmp_dict = {"tokens":bytes_list,"count":value}
        words_list.append(tmp_dict)
        for j in range(len(bytes_list)-1):
            pair = (bytes_list[j], bytes_list[j+1])
            freq_dict[pair] = freq_dict.get(pair, 0) + value
            tmp_set = locat_dict.get(pair, set())
            tmp_set.add((i, j))
            locat_dict[pair] = tmp_set
    freq_list = [(-count, DecidingPair(pair)) for pair, count in freq_dict.items()]
    heapq.heapify(freq_list)

    # Perform merges
    merges :list[tuple[bytes, bytes]] = []
    vocab :dict[int, bytes] = {}
    have_merged = 0
    next_byte_value = len(origin_vocab)
    # print("Initial freq_dict:", freq_dict,"have_merged:", have_merged, "num_merges:", num_merges)
    # print("original freq (2, 4):", freq_dict.get((b'2', b'4'), 0))
    while have_merged < num_merges and freq_list:
        
        top_pair = heapq.heappop(freq_list)
        neg_freq, pair_tuple = top_pair[0], top_pair[1].pair
        if neg_freq != -freq_dict.get(pair_tuple, 0):
            continue  # Outdated entry, skip
        # del freq_dict[pair_tuple]
        freq_dict[pair_tuple] = 0
        merges.append(pair_tuple)
        # if have_merged == 194:
        #     print("merge . . in words:", [words_list[i] for (i, _) in locat_dict.get((b'.', b'.'), None)])
        # if have_merged <= 195:
        #     print("have_merged:", have_merged,"merged pairs", pair_tuple, \
        #           "freq_dict[( .,..)]", freq_dict.get((b' .', b'..'), 0))
        new_bytes = pair_tuple[0] + pair_tuple[1]
        # print("merges:", merges)
        vocab[next_byte_value] = new_bytes
        next_byte_value += 1
        have_merged += 1
        changed_freq :set[tuple[bytes, bytes]] = set()
        while locat_dict.get(pair_tuple, None):
            # print("freq_dict", freq_dict)
            locations = locat_dict[pair_tuple]
            loc = sorted(list(locations), key=lambda x: (x[0], x[1]), reverse=True).pop()
            locations.discard(loc)
            locat_dict[pair_tuple] = locations
            word_idx, byte_idx = loc
            word, count = words_list[word_idx]["tokens"], words_list[word_idx]["count"]
            word_len = len(word)
            if byte_idx != 0:
                pre_byte, cur_byte = word[byte_idx - 1], word[byte_idx]
                # print("pre_byte:", pre_byte, "cur_byte:", cur_byte, "count:", count, freq_dict)
                freq_dict[(pre_byte, cur_byte)] -= count
                freq_dict[(pre_byte, new_bytes)] = freq_dict.get((pre_byte, new_bytes), 0) + count
                changed_freq.add((pre_byte, new_bytes))
                changed_freq.add((pre_byte, cur_byte))
                loc_set = locat_dict.get((pre_byte, cur_byte), set())
                loc_set.discard((word_idx, byte_idx - 1))
                locat_dict[(pre_byte, cur_byte)] = loc_set
                loc_set1 = locat_dict.get((pre_byte, new_bytes), set())
                loc_set1.add((word_idx, byte_idx - 1))
                locat_dict[(pre_byte, new_bytes)] = loc_set1
            
            if byte_idx + 2 < word_len:
                cur_byte, post_byte = word[byte_idx + 1], word[byte_idx + 2]
                freq_dict[(cur_byte, post_byte)] -= count
                freq_dict[(new_bytes, post_byte)] = freq_dict.get((new_bytes, post_byte), 0) + count
                changed_freq.add((new_bytes, post_byte))
                changed_freq.add((cur_byte, post_byte))
                loc_set = locat_dict.get((cur_byte, post_byte), set())
                loc_set.discard((word_idx, byte_idx + 1))
                locat_dict[(cur_byte, post_byte)] = loc_set
                loc_set1 = locat_dict.get((new_bytes, post_byte), set())
                loc_set1.add((word_idx, byte_idx))
                locat_dict[(new_bytes, post_byte)] = loc_set1
                for k in range(byte_idx + 2, word_len - 1):
                    pair = (word[k], word[k+1])
                    loc_set = locat_dict.get(pair, set())
                    loc_set.discard((word_idx, k))
                    loc_set.add((word_idx, k - 1))
                    locat_dict[pair] = loc_set
            words_list[word_idx]["tokens"] = word[:byte_idx] + [new_bytes] + word[byte_idx + 2:]
            # if have_merged == 195:
            #     print("freq_dict[( .,..)]", freq_dict.get((b' .', b'..'), 0),"word",words_list[word_idx])
        for pair in changed_freq:
            heapq.heappush(freq_list, (-freq_dict[pair], DecidingPair(pair)))
    # print("Initial freq_list:", freq_list,"have_merged:", have_merged, "num_merges:", num_merges)
    origin_vocab.update(vocab)
    
    return origin_vocab, merges
        



