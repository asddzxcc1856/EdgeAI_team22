# The organizer's template (no compression, ratio 1.0x), used to validate the local harness.
class KVCompressor:
    def __init__(self, model, tokenizer):
        pass

    def compress(self, kv, queries, info):
        return [(k.clone(), v.clone()) for k, v in kv]

    def decompress(self, compressed):
        return compressed
