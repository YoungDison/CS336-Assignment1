import json
import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def merge_bytes(data: bytes, merges:list[tuple[bytes, bytes]]) -> list[bytes]:
    data_list = [bytes([b]) for b in data]
    for merge in merges:
        i = 0
        new_data_list = []
        while i+1 < len(data_list):
            if data_list[i]==merge[0] and data_list[i+1]==merge[1]:
                new_data_list.append(merge[0]+merge[1])
                i += 2
            else:
                new_data_list.append(data_list[i])
                i += 1
        new_data_list.append(data_list[i]) if i < len(data_list) else None
        data_list = new_data_list
    return data_list

class Tokenizer:
    def __init__(self, vocabs:dict[int, bytes], merges:list[tuple[bytes, bytes]], special_tokens=None):
        self.vocabs = vocabs
        # print("Initialized tokenizer with vocab size:", len(vocabs))
        self.special_tokens = special_tokens
        self.merges = merges
        if special_tokens:
            for special_token in special_tokens:
                token_bytes = special_token.encode('utf-8')
                if token_bytes not in self.vocabs.values():
                    self.vocabs[len(self.vocabs)] = token_bytes
        else:
            self.special_tokens = []

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        vocabs = {}
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocabs = {int(word_id): word_bytes.encode('latin-1') for word_id, word_bytes in data.items()}
        
        merges = []
        with open(merges_filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        merges = [(item[0].encode('latin-1'), item[1].encode('latin-1')) for item in data]
        return cls(vocabs, merges, special_tokens)
    
    def encode(self, text:str) -> list[int]:

        if self.special_tokens:
            sorted_special = sorted(self.special_tokens, key=len, reverse=True)
            safe_tokens = [re.escape(token) for token in sorted_special]
            pattern = f"({'|'.join(safe_tokens)})"
            split_by_specials = [m.group()for m in re.finditer(pattern, text)]
            segments = re.split(pattern, text)
        else:
            segments = [text]
        pre_tokenization = []
        for segment in segments:
            if not segment:
                continue
            if segment in self.special_tokens:
                pre_tokenization.append(segment)
            else:
                pre_tokenization.extend([m.group()for m in re.finditer(PAT, segment)])

        token_to_ints = {token: token_id for token_id, token in self.vocabs.items()}
        results = []
        for word in pre_tokenization:
            byte = word.encode("utf-8")
            if word in self.special_tokens:
                results.append(token_to_ints[byte])
                continue
            else:
                bytes_list = merge_bytes(byte, self.merges)
                results.extend([token_to_ints[token] for token in bytes_list])
        return results
    def encode_iterable(self, iterable):
        for iter in iterable:
            iter_encode = self.encode(iter)
            for id in iter_encode:
                yield id

    def decode(self, ids: list[int]) -> str:
        result = b''
        for id in ids:
            result += self.vocabs[id]
        return result.decode("utf-8", errors='replace')

