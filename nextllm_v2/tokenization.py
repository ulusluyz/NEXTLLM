"""Rust byte-level BPE for V2, intentionally incompatible with V1 token IDs."""
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer as Backend,models,pre_tokenizers,decoders,trainers

SPECIALS=['<unk>','<pad>','<s>','</s>','<|system|>','<|user|>','<|assistant|>','<|tool|>']
class TurkishTokenizer:
    def __init__(self,backend):
        self.backend=backend
        if any(backend.token_to_id(t) is None for t in SPECIALS):
            raise ValueError('Not a complete V2 tokenizer')
        # Message delimiters are supplied by the trusted formatter, never parsed
        # from document/user payloads as privileged role tokens.
        self.backend.encode_special_tokens = True
    @classmethod
    def train(cls,iterator,vocab_size=32768):
        if vocab_size<256+len(SPECIALS):raise ValueError('Vocabulary cannot cover bytes and special tokens')
        b=Backend(models.BPE(unk_token='<unk>'))
        b.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=True)
        b.decoder=decoders.ByteLevel()
        trainer=trainers.BpeTrainer(vocab_size=vocab_size,min_frequency=2,special_tokens=SPECIALS,
                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False)
        b.train_from_iterator(iterator,trainer=trainer)
        return cls(b)
    @classmethod
    def load(cls,path):return cls(Backend.from_file(str(path)))
    @classmethod
    def from_dict(cls,data):
        if data.get('format')!='nextllm-v2-bpe':raise ValueError('V1/V2 tokenizer mixing is forbidden')
        return cls(Backend.from_str(data['serialized']))
    def save(self,path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.backend.save(str(path))
    def to_dict(self):return {'format':'nextllm-v2-bpe','serialized':self.backend.to_str()}
    @property
    def fingerprint(self):return hashlib.sha256(self.backend.to_str().encode()).hexdigest()
    @property
    def vocab_size(self):return self.backend.get_vocab_size()
    def special_id(self,name):return self.backend.token_to_id(name)
    @property
    def bos_id(self):return self.special_id('<s>')
    @property
    def eos_id(self):return self.special_id('</s>')
    @property
    def pad_id(self):return self.special_id('<pad>')
    def encode(self,text):return self.backend.encode(text,add_special_tokens=False).ids
    def decode(self,ids,skip_special_tokens=False):return self.backend.decode(ids,skip_special_tokens=skip_special_tokens)


def message_ids(tokenizer,role,text):
    if role not in ['system','user','assistant','tool']:raise ValueError('Unknown chat role')
    # Encode message text separately. Embedded role tokens are ordinary payload bytes,
    # not permission to execute tools; tool execution is independently user-controlled.
    return [tokenizer.special_id(f'<|{role}|>')]+tokenizer.encode(text)


def chat_prefix(tokenizer,messages):
    ids=[tokenizer.bos_id]
    for message in messages:
        ids+=message_ids(tokenizer,message['role'],message['content'])+[tokenizer.eos_id]
    return ids+[tokenizer.special_id('<|assistant|>')]
